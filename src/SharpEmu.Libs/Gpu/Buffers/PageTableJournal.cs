// Copyright (C) 2026 SharpEmu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

using System.Collections.Concurrent;

namespace SharpEmu.Libs.Gpu.Buffers;

// SHARPEMU_STRICT_DEVICE_ADDRESS=1 only: the last value recorded into each device-address page-table entry, with the
// submission tick and the writer, so a fault on a page the fallback believes installed tells whether its entry was never
// written, written after the faulting work, or overwritten with 0.
internal static class PageTableJournal
{
    internal static readonly bool Enabled = Environment.GetEnvironmentVariable("SHARPEMU_STRICT_DEVICE_ADDRESS") == "1";

    private static readonly ConcurrentDictionary<ulong, (ulong Value, ulong Tick, string Writer, int Writes)> Pages = new();

    internal static void Note(ulong firstPage, ReadOnlySpan<ulong> values, ulong tick, string writer)
    {
        if (!Enabled) return;
        for (var index = 0; index < values.Length; index++)
        {
            var page = firstPage + (ulong)index;
            var value = values[index];
            Pages.AddOrUpdate(page, (value, tick, writer, 1), (_, old) => (value, tick, writer, old.Writes + 1));
        }
    }

    internal static string Describe(ulong address)
    {
        if (!PageOwnerTable.TryGetPageRange(address, 1, out var page, out _)) return "page=outside-table";
        return Pages.TryGetValue(page, out var entry)
            ? $"page={page} last_value=0x{entry.Value:X} last_tick={entry.Tick} writer={entry.Writer} writes={entry.Writes}"
            : $"page={page} never_written";
    }
}
