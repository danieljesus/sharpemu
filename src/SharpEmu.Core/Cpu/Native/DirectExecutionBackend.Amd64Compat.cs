// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Threading;
using Iced.Intel;
using SharpEmu.Core.Cpu.Emulation;

namespace SharpEmu.Core.Cpu.Native;

// Recover supported instructions only after an illegal-instruction fault.
// Leave native instructions and unrelated register values unchanged.
public sealed partial class DirectExecutionBackend
{
    // Byte offset of Xmm0 within the Win64 CONTEXT record: FltSave (the XMM_SAVE_AREA32/FXSAVE
    // image) starts right after Rip at offset 256, and XmmRegisters[0] sits 160 bytes into that
    // area (32-byte header + 8 legacy x87/MMX slots x 16 bytes). 256 + 160 = 416 (0x1A0). Cross-
    // checked against this file's own Win64ContextSize (0x4D0): rebuilding the whole CONTEXT
    // layout field-by-field from offset 0 lands on the same 0x4D0 total, which would not happen
    // if this offset (or anything before it) were wrong.
    private const int Win64ContextXmm0Offset = 0x1A0;

    private static int _sse4aSoftwareFallbackAnnounced;
    private static long _sse4aInstructionsEmulated;
    private static int _monitorxSoftwareFallbackAnnounced;
    private static long _monitorxInstructionsEmulated;
    private static int _clzeroSoftwareFallbackAnnounced;
    private static long _clzeroInstructionsEmulated;
    private static int _cacheLineFlushSoftwareFallbackAnnounced;
    private static long _cacheLineFlushesEmulated;

    private unsafe bool TryRecoverAmdCompatInstruction(void* contextRecord, ulong rip)
    {
        if (TryRecoverMonitorxMwaitx(contextRecord, rip))
        {
            return true;
        }

        // EXTRQ and INSERTQ need the current vector register values.
        // Use recovery only when the signal context contains these values.
        return (OperatingSystem.IsWindows() || _posixXmmContextBridged) &&
            TryRecoverSse4aExtractInsert(contextRecord, rip);
    }

    private unsafe bool TryRecoverMonitorxMwaitx(void* contextRecord, ulong rip)
    {
        // MONITORX (0F 01 FA) and MWAITX (0F 01 FB) are fixed 3-byte encodings with no
        // ModRM/SIB/displacement/immediate, so a raw byte compare is sufficient and unambiguous.
        var opcode = new byte[3];
        if (!TryReadExecutableBytes(rip, opcode) ||
            opcode[0] != 0x0F || opcode[1] != 0x01 || (opcode[2] != 0xFA && opcode[2] != 0xFB))
        {
            return false;
        }

        // PS5 titles use this pair in idle/wait loops: MONITORX arms a monitor on a cache line
        // and MWAITX blocks until that line is written (or a timeout elapses). Hosts without
        // the extension raise #UD on either one. We do not model the monitor itself, only its
        // observable effect on guest forward progress: MONITORX becomes a no-op (arming a
        // watch we never honour has no side effect of its own) and MWAITX becomes a plain
        // thread yield, i.e. treat the awaited condition as already satisfied so the guest
        // loop keeps making progress instead of executing an illegal opcode forever.
        if (opcode[2] == 0xFB)
        {
            Thread.Yield();
        }

        WriteCtxU64(contextRecord, CTX_RIP, rip + 3);

        Interlocked.Increment(ref _monitorxInstructionsEmulated);
        if (Interlocked.Exchange(ref _monitorxSoftwareFallbackAnnounced, 1) == 0)
        {
            Console.Error.WriteLine(
                "[LOADER][INFO] Host lacks AMD MONITORX/MWAITX used by the guest; " +
                "emulating those instructions in software.");
        }

        return true;
    }

    // Upper bounds for one CLZERO recovery: instructions stepped and bytes zeroed before control
    // returns to native code (the next CLZERO simply faults again and continues the run).
    private const int ClzeroRunMaxInstructions = 1 << 16;
    private const ulong ClzeroRunMaxBytes = 64UL << 20;
    private const int ClzeroLine = 64;
    private const uint ArithmeticFlagsMask = 0x8D5;

    private static readonly byte[] ClzeroZeroes = new byte[256 * 1024];

    private unsafe bool TryRecoverClzero(void* contextRecord, ulong rip)
    {
        // CLZERO zeroes the 64-byte line containing rAX. Guests clear buffers with long runs of
        // it, either unrolled (CLZERO; LEA RAX,[base+n*64]; CLZERO; ...) or in a loop
        // (CLZERO; ADD RAX,64; CMP RAX,end; JB back), so one #UD per line would cost seconds per
        // frame. CLWB and CLFLUSHOPT, missing on older Intel hosts, show up in the same kind of
        // loops (CLWB [RDX]; ADD RDX,64; CMP RDX,RSI; JBE back). After the faulting instruction,
        // keep stepping the register-only instructions that feed it, zero each contiguous CLZERO
        // span with one write, and resume native code at the first instruction this does not
        // model. Every stepped instruction touches only GPRs (and the fused CMP/Jcc writes the
        // flags CMP would), so stopping anywhere is exact.
        if (!TryDecodeClzeroRun(rip, out var instruction) || !IsCacheLineOp(in instruction) ||
            ActiveCpuContext is not { } context)
        {
            return false;
        }

        var memory = context.Memory;
        Span<ulong> snapshot = stackalloc ulong[17];
        var spanStart = 0UL;
        var spanEnd = 0UL;
        var spanRip = rip;
        var current = rip;
        var covered = 0UL;
        var lines = 0L;
        var flushes = 0L;
        var lastLineOpRip = 0UL;
        var lastLineOpEnd = 0UL;
        var lastLineOpZeroes = false;

        for (var steps = 0; steps < ClzeroRunMaxInstructions && covered < ClzeroRunMaxBytes; steps++)
        {
            if (instruction.Mnemonic == Mnemonic.Clzero)
            {
                var address = ReadCtxU64(contextRecord, CTX_RAX);
                if (instruction.Code == Code.Clzerod)
                {
                    address &= 0xFFFF_FFFF;
                }
                else if (instruction.Code != Code.Clzeroq)
                {
                    break;
                }

                var line = address & ~(ulong)(ClzeroLine - 1);
                if (spanEnd == spanStart || line != spanEnd)
                {
                    if (!FlushClzeroSpan(memory, spanStart, spanEnd))
                    {
                        RestoreGprs(contextRecord, snapshot);
                        current = spanRip;
                        lines = 0;
                        break;
                    }

                    SaveGprs(contextRecord, snapshot);
                    spanRip = current;
                    spanStart = line;
                    spanEnd = line;
                }

                spanEnd += ClzeroLine;
                covered += ClzeroLine;
                lines++;
                lastLineOpRip = instruction.Code == Code.Clzeroq ? current : 0;
                lastLineOpZeroes = true;
                current += (ulong)instruction.Length;
                lastLineOpEnd = current;
            }
            else if (IsCacheLineOp(in instruction))
            {
                // CLWB/CLFLUSHOPT only write a line back to (or evict it from) the cache
                // hierarchy; host memory is coherent, so they have no data effect to model.
                covered += ClzeroLine;
                flushes++;
                lastLineOpRip = current;
                lastLineOpZeroes = false;
                current += (ulong)instruction.Length;
                lastLineOpEnd = current;
            }
            else if (TryStepClzeroFeeder(contextRecord, in instruction))
            {
                current += (ulong)instruction.Length;
            }
            else
            {
                var addRip = current;
                if (!TryStepClzeroLoopBranch(contextRecord, in instruction, ref current, out var loop))
                {
                    break;
                }

                // A loop whose body is exactly <line op>; ADD counter,64; CMP counter,limit; Jcc
                // back to that line op touches [counter, limit) line by line: do the remaining
                // trips at once instead of decoding four instructions per line. A zeroing loop
                // must also address its lines through the counter (RAX for CLZERO).
                if (current == lastLineOpRip && addRip == lastLineOpEnd && loop.Step == ClzeroLine &&
                    loop.Condition is ConditionCode.b or ConditionCode.be &&
                    (!lastLineOpZeroes || loop.CounterOffset == CTX_RAX))
                {
                    var counter = ReadCtxU64(contextRecord, loop.CounterOffset);
                    var remaining = loop.Limit - counter;
                    var trips = loop.Condition == ConditionCode.b
                        ? remaining / ClzeroLine + (remaining % ClzeroLine != 0 ? 1UL : 0UL)
                        : remaining / ClzeroLine + 1;
                    var budget = (ClzeroRunMaxBytes - Math.Min(covered, ClzeroRunMaxBytes)) / ClzeroLine;
                    var capped = trips > budget;
                    if (capped)
                    {
                        trips = budget;
                    }

                    if (lastLineOpZeroes)
                    {
                        var line = counter & ~(ulong)(ClzeroLine - 1);
                        if (trips > 0 && line != spanEnd)
                        {
                            if (!FlushClzeroSpan(memory, spanStart, spanEnd))
                            {
                                RestoreGprs(contextRecord, snapshot);
                                current = spanRip;
                                lines = 0;
                                break;
                            }

                            SaveGprs(contextRecord, snapshot);
                            spanRip = current;
                            spanStart = line;
                            spanEnd = line;
                        }

                        spanEnd += trips * ClzeroLine;
                        lines += (long)trips;
                    }
                    else
                    {
                        flushes += (long)trips;
                    }

                    covered += trips * ClzeroLine;
                    counter += trips * ClzeroLine;
                    WriteCtxU64(contextRecord, loop.CounterOffset, counter);
                    WriteCtxU32(contextRecord, CTX_EFLAGS,
                        (ReadCtxU32(contextRecord, CTX_EFLAGS) & ~ArithmeticFlagsMask) | CompareFlags(counter, loop.Limit));
                    if (capped)
                    {
                        break;
                    }

                    current = loop.FallThrough;
                }
            }

            if (!TryDecodeClzeroRun(current, out instruction))
            {
                break;
            }
        }

        if (spanEnd != spanStart && !FlushClzeroSpan(memory, spanStart, spanEnd))
        {
            RestoreGprs(contextRecord, snapshot);
            current = spanRip;
        }

        if (current == rip)
        {
            return false;
        }

        WriteCtxU64(contextRecord, CTX_RIP, current);

        Interlocked.Add(ref _clzeroInstructionsEmulated, lines);
        Interlocked.Add(ref _cacheLineFlushesEmulated, flushes);
        if (ClzeroStats)
        {
            RecordClzeroTrap(rip);
        }

        if (lines > 0 && Interlocked.Exchange(ref _clzeroSoftwareFallbackAnnounced, 1) == 0)
        {
            Console.Error.WriteLine(
                "[LOADER][INFO] Host lacks AMD CLZERO used by the guest; emulating it in software.");
        }

        if (flushes > 0 && Interlocked.Exchange(ref _cacheLineFlushSoftwareFallbackAnnounced, 1) == 0)
        {
            Console.Error.WriteLine(
                "[LOADER][INFO] Host lacks CLWB/CLFLUSHOPT used by the guest; emulating them in software " +
                "(host memory is coherent, so they have no data effect).");
        }

        return true;
    }

    private static bool IsCacheLineOp(in Instruction instruction) =>
        instruction.Mnemonic == Mnemonic.Clzero ||
        (instruction.Mnemonic is Mnemonic.Clwb or Mnemonic.Clflushopt && instruction.Op0Kind == OpKind.Memory);

    // Guest code is not rewritten at run time, so a decoded instruction stays valid for its RIP.
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, Instruction> ClzeroDecodeCache = new();
    private static readonly bool ClzeroStats = Environment.GetEnvironmentVariable("SHARPEMU_CLZERO_STATS") == "1";
    private static readonly System.Collections.Concurrent.ConcurrentDictionary<ulong, long> ClzeroTrapSites = new();
    private static readonly System.Diagnostics.Stopwatch ClzeroStatsClock = System.Diagnostics.Stopwatch.StartNew();
    private static long _clzeroTraps;
    private static long _clzeroStatsLast;

    private bool TryDecodeClzeroRun(ulong rip, out Instruction instruction)
    {
        if (ClzeroDecodeCache.TryGetValue(rip, out instruction))
        {
            return true;
        }

        if (!TryReadFaultingInstruction(rip, out instruction))
        {
            return false;
        }

        if (ClzeroDecodeCache.Count < 1 << 16)
        {
            ClzeroDecodeCache.TryAdd(rip, instruction);
        }

        return true;
    }

    private static void RecordClzeroTrap(ulong rip)
    {
        var traps = Interlocked.Increment(ref _clzeroTraps);
        ClzeroTrapSites.AddOrUpdate(rip, 1, static (_, count) => count + 1);
        var now = ClzeroStatsClock.ElapsedMilliseconds;
        var last = Interlocked.Read(ref _clzeroStatsLast);
        if (now - last < 2000 || Interlocked.CompareExchange(ref _clzeroStatsLast, now, last) != last)
        {
            return;
        }

        var top = ClzeroTrapSites.OrderByDescending(static pair => pair.Value).Take(6)
            .Select(static pair => $"0x{pair.Key:X}:{pair.Value}");
        Console.Error.WriteLine(
            $"[LOADER][PERF] clzero traps={traps} lines={Interlocked.Read(ref _clzeroInstructionsEmulated)} sites={ClzeroTrapSites.Count} top={string.Join(' ', top)}");
    }

    private static bool FlushClzeroSpan(SharpEmu.HLE.ICpuMemory memory, ulong start, ulong end)
    {
        for (var address = start; address < end;)
        {
            var chunk = (int)Math.Min(end - address, (ulong)ClzeroZeroes.Length);
            if (!memory.TryWrite(address, ClzeroZeroes.AsSpan(0, chunk)))
            {
                return false;
            }

            address += (ulong)chunk;
        }

        return true;
    }

    private static readonly int[] GprOffsets =
    {
        CTX_RAX, CTX_RCX, CTX_RDX, CTX_RBX, CTX_RSP, CTX_RBP, CTX_RSI, CTX_RDI,
        CTX_R8, CTX_R9, CTX_R10, CTX_R11, CTX_R12, CTX_R13, CTX_R14, CTX_R15,
    };

    private unsafe static void SaveGprs(void* contextRecord, Span<ulong> snapshot)
    {
        for (var i = 0; i < GprOffsets.Length; i++)
        {
            snapshot[i] = ReadCtxU64(contextRecord, GprOffsets[i]);
        }

        snapshot[GprOffsets.Length] = ReadCtxU32(contextRecord, CTX_EFLAGS);
    }

    private unsafe static void RestoreGprs(void* contextRecord, ReadOnlySpan<ulong> snapshot)
    {
        for (var i = 0; i < GprOffsets.Length; i++)
        {
            WriteCtxU64(contextRecord, GprOffsets[i], snapshot[i]);
        }

        WriteCtxU32(contextRecord, CTX_EFLAGS, (uint)snapshot[GprOffsets.Length]);
    }

    // MOV r32/r64 from a GPR or an immediate, and LEA r32/r64: they write one GPR and no flags.
    private unsafe bool TryStepClzeroFeeder(void* contextRecord, in Instruction instruction)
    {
        if (instruction.Op0Kind != OpKind.Register ||
            !TryGetGprSlot(instruction.Op0Register, out var destOffset, out var size))
        {
            return false;
        }

        ulong value;
        switch (instruction.Mnemonic)
        {
            case Mnemonic.Lea:
                if (instruction.Op1Kind != OpKind.Memory || !TryComputeMemoryAddress(contextRecord, in instruction, out value))
                {
                    return false;
                }

                break;

            case Mnemonic.Mov when instruction.Op1Kind == OpKind.Register:
                if (!TryGetGprSlot(instruction.Op1Register, out var sourceOffset, out var sourceSize) || sourceSize != size)
                {
                    return false;
                }

                value = ReadCtxU64(contextRecord, sourceOffset);
                break;

            case Mnemonic.Mov when instruction.Op1Kind is OpKind.Immediate32 or OpKind.Immediate64 or OpKind.Immediate32to64:
                value = instruction.GetImmediate(1);
                break;

            default:
                return false;
        }

        WriteCtxU64(contextRecord, destOffset, size == GprOperandSize.Bits64 ? value : value & 0xFFFF_FFFF);
        return true;
    }

    // ADD r64,imm; CMP r64,r64|imm; Jcc rel taken as one unit, so the flags ADD leaves never
    // escape: CMP overwrites them and the unit writes exactly what CMP would.
    private readonly record struct ClzeroLoop(int CounterOffset, ulong Step, ulong Limit, ConditionCode Condition, ulong FallThrough);

    // Flags of CMP a,b (64-bit): CF, PF, AF, ZF, SF and OF.
    private static uint CompareFlags(ulong a, ulong b)
    {
        var result = a - b;
        var flags = 0u;
        if (a < b) flags |= 0x001;
        if ((System.Numerics.BitOperations.PopCount((uint)(result & 0xFF)) & 1) == 0) flags |= 0x004;
        if (((a ^ b ^ result) & 0x10) != 0) flags |= 0x010;
        if (result == 0) flags |= 0x040;
        if ((long)result < 0) flags |= 0x080;
        if ((long)((a ^ b) & (a ^ result)) < 0) flags |= 0x800;
        return flags;
    }

    private unsafe bool TryStepClzeroLoopBranch(void* contextRecord, in Instruction add, ref ulong current, out ClzeroLoop loop)
    {
        loop = default;
        if (add.Mnemonic != Mnemonic.Add || add.Op0Kind != OpKind.Register ||
            add.Op1Kind is not (OpKind.Immediate8to64 or OpKind.Immediate32to64) ||
            !TryGetGpr64Offset(add.Op0Register, out var counterOffset))
        {
            return false;
        }

        var cmpRip = current + (ulong)add.Length;
        if (!TryDecodeClzeroRun(cmpRip, out var cmp) || cmp.Mnemonic != Mnemonic.Cmp ||
            cmp.Op0Kind != OpKind.Register || cmp.Op0Register != add.Op0Register)
        {
            return false;
        }

        ulong limit;
        if (cmp.Op1Kind == OpKind.Register && TryGetGpr64Offset(cmp.Op1Register, out var limitOffset))
        {
            limit = ReadCtxU64(contextRecord, limitOffset);
        }
        else if (cmp.Op1Kind is OpKind.Immediate8to64 or OpKind.Immediate32to64)
        {
            limit = cmp.GetImmediate(1);
        }
        else
        {
            return false;
        }

        var jccRip = cmpRip + (ulong)cmp.Length;
        if (!TryDecodeClzeroRun(jccRip, out var jcc) || !jcc.IsJccShortOrNear)
        {
            return false;
        }

        var counter = ReadCtxU64(contextRecord, counterOffset) + add.GetImmediate(1);
        var flags = CompareFlags(counter, limit);

        bool taken;
        switch (jcc.ConditionCode)
        {
            case ConditionCode.b: taken = (flags & 0x001) != 0; break;
            case ConditionCode.ae: taken = (flags & 0x001) == 0; break;
            case ConditionCode.e: taken = (flags & 0x040) != 0; break;
            case ConditionCode.ne: taken = (flags & 0x040) == 0; break;
            case ConditionCode.be: taken = (flags & 0x041) != 0; break;
            case ConditionCode.a: taken = (flags & 0x041) == 0; break;
            default: return false;
        }

        WriteCtxU64(contextRecord, counterOffset, counter);
        WriteCtxU32(contextRecord, CTX_EFLAGS, (ReadCtxU32(contextRecord, CTX_EFLAGS) & ~ArithmeticFlagsMask) | flags);
        var fallThrough = jccRip + (ulong)jcc.Length;
        loop = new ClzeroLoop(counterOffset, add.GetImmediate(1), limit, jcc.ConditionCode, fallThrough);
        current = taken ? jcc.NearBranchTarget : fallThrough;
        return true;
    }

    private unsafe bool TryRecoverSse4aExtractInsert(void* contextRecord, ulong rip)
    {
        if (!OperatingSystem.IsWindows() && !_posixXmmContextBridged ||
            !TryReadFaultingInstruction(rip, out var instruction))
        {
            return false;
        }

        var isExtrq = instruction.Mnemonic == Mnemonic.Extrq;
        var isInsertq = instruction.Mnemonic == Mnemonic.Insertq;
        if (!isExtrq && !isInsertq)
        {
            return false;
        }

        var isImmediateExtrq = isExtrq && instruction.OpCount == 3;
        var isRegisterExtrq = isExtrq && instruction.OpCount == 2;
        var isImmediateInsertq = isInsertq && instruction.OpCount == 4;
        if (!isImmediateExtrq && !isRegisterExtrq && !isImmediateInsertq)
        {
            return false;
        }

        if (instruction.GetOpKind(0) != OpKind.Register ||
            !TryGetXmmOffset(instruction.GetOpRegister(0), out var destOffset))
        {
            return false;
        }

        var destLow = ReadCtxU64(contextRecord, destOffset);
        if (isExtrq)
        {
            int length;
            int index;
            if (isRegisterExtrq)
            {
                if (instruction.GetOpKind(1) != OpKind.Register ||
                    !TryGetXmmOffset(instruction.GetOpRegister(1), out var controlOffset))
                {
                    return false;
                }

                // AMD defines the register form's field length in xmm2[5:0] and its start
                // index in xmm2[13:8]. Other control bits do not affect the instruction.
                var control = ReadCtxU64(contextRecord, controlOffset);
                length = (int)(control & 0x3F);
                index = (int)((control >> 8) & 0x3F);
            }
            else
            {
                length = (int)instruction.GetImmediate(1);
                index = (int)instruction.GetImmediate(2);
            }

            WriteCtxU64(contextRecord, destOffset, Sse4aBitFieldEmulator.ExtractBitField(destLow, length, index));
            WriteCtxU64(contextRecord, destOffset + 8, 0);
        }
        else
        {
            if (instruction.GetOpKind(1) != OpKind.Register ||
                !TryGetXmmOffset(instruction.GetOpRegister(1), out var srcOffset))
            {
                return false;
            }

            var length = (int)instruction.GetImmediate(2);
            var index = (int)instruction.GetImmediate(3);
            WriteCtxU64(contextRecord, destOffset, Sse4aBitFieldEmulator.InsertBitField(
                destLow, ReadCtxU64(contextRecord, srcOffset), length, index));
            WriteCtxU64(contextRecord, destOffset + 8, 0);
        }

        WriteCtxU64(contextRecord, CTX_RIP, rip + (ulong)instruction.Length);

        Interlocked.Increment(ref _sse4aInstructionsEmulated);
        if (Interlocked.Exchange(ref _sse4aSoftwareFallbackAnnounced, 1) == 0)
        {
            Console.Error.WriteLine(
                "[LOADER][INFO] Host lacks SSE4a EXTRQ/INSERTQ used by the guest; " +
                "emulating those instructions in software.");
        }

        return true;
    }

    // Maps an Iced XMM register to its byte offset in the Win64 CONTEXT record. Written as an
    // explicit switch (rather than arithmetic on the Register enum) to match the style already
    // used by TryGetGprSlot/TryGetGpr64Offset in DirectExecutionBackend.IllegalInstruction.cs.
    private static bool TryGetXmmOffset(Register register, out int offset)
    {
        switch (register)
        {
            case Register.XMM0: offset = Win64ContextXmm0Offset + 16 * 0; return true;
            case Register.XMM1: offset = Win64ContextXmm0Offset + 16 * 1; return true;
            case Register.XMM2: offset = Win64ContextXmm0Offset + 16 * 2; return true;
            case Register.XMM3: offset = Win64ContextXmm0Offset + 16 * 3; return true;
            case Register.XMM4: offset = Win64ContextXmm0Offset + 16 * 4; return true;
            case Register.XMM5: offset = Win64ContextXmm0Offset + 16 * 5; return true;
            case Register.XMM6: offset = Win64ContextXmm0Offset + 16 * 6; return true;
            case Register.XMM7: offset = Win64ContextXmm0Offset + 16 * 7; return true;
            case Register.XMM8: offset = Win64ContextXmm0Offset + 16 * 8; return true;
            case Register.XMM9: offset = Win64ContextXmm0Offset + 16 * 9; return true;
            case Register.XMM10: offset = Win64ContextXmm0Offset + 16 * 10; return true;
            case Register.XMM11: offset = Win64ContextXmm0Offset + 16 * 11; return true;
            case Register.XMM12: offset = Win64ContextXmm0Offset + 16 * 12; return true;
            case Register.XMM13: offset = Win64ContextXmm0Offset + 16 * 13; return true;
            case Register.XMM14: offset = Win64ContextXmm0Offset + 16 * 14; return true;
            case Register.XMM15: offset = Win64ContextXmm0Offset + 16 * 15; return true;
            default:
                offset = 0;
                return false;
        }
    }
}
