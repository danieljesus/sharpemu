// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Threading;

namespace SharpEmu.HLE;

// The guest instructions the host CPU lacks trap (#UD) and are emulated by the backend's handlers. Each trap is counted by
// the handler that recovered it, with the time spent in the handlers, and reported beside the videoout perf line.
public static class IllegalInstructionTally
{
    public enum Kind
    {
        Clzero,
        Bmi,
        AmdCompat,
        Sha,
        Unhandled,
        Count,
    }

    private static readonly long[] Traps = new long[(int)Kind.Count];
    private static readonly long[] Ticks = new long[(int)Kind.Count];

    public static void Note(Kind kind, long startTimestamp)
    {
        Interlocked.Increment(ref Traps[(int)kind]);
        Interlocked.Add(ref Ticks[(int)kind], Stopwatch.GetTimestamp() - startTimestamp);
    }

    // The traps and handler milliseconds since the last report, or empty without any.
    public static string TakeReport()
    {
        StringBuilder? text = null;
        for (var kind = 0; kind < (int)Kind.Count; kind++)
        {
            var traps = Interlocked.Exchange(ref Traps[kind], 0);
            var ticks = Interlocked.Exchange(ref Ticks[kind], 0);
            if (traps == 0) continue;
            text ??= new StringBuilder(" ud=");
            text.Append(CultureInfo.InvariantCulture,
                $"{((Kind)kind).ToString().ToLowerInvariant()}:{traps}/{ticks * 1000.0 / Stopwatch.Frequency:F1}ms,");
        }

        return text?.ToString() ?? string.Empty;
    }
}
