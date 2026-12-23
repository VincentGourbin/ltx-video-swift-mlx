// LTXMemoryManager.swift - Centralized memory management for LTX-2
// Copyright 2025

import Foundation
@preconcurrency import MLX
import os

/// Centralized GPU memory management for the LTX-2 generation pipeline.
///
/// Provides structured memory monitoring, cache clearing, and phase-based
/// cache limit control. Use this to inspect or manually manage GPU memory
/// between generation runs.
///
/// ## Monitoring
/// ```swift
/// LTXMemoryManager.logMemoryState("before generation")
/// // ... generate video ...
/// LTXMemoryManager.logMemoryState("after generation")
/// ```
///
/// ## Manual Cleanup
/// ```swift
/// LTXMemoryManager.fullCleanup()  // clear cache + synchronize
/// ```
///
/// - Note: The pipeline automatically calls these methods at phase transitions
///   when ``MemoryOptimizationConfig`` is configured.
public enum LTXMemoryManager {

    /// Clear the GPU buffer cache
    public static func clearCache() {
        Memory.clearCache()
    }

    /// Full cleanup: clear cache and force synchronization
    public static func fullCleanup() {
        Memory.clearCache()
        eval([MLXArray]())
    }

    /// Log current GPU memory state
    public static func logMemoryState(_ label: String = "") {
        let snapshot = Memory.snapshot()
        let prefix = label.isEmpty ? "[MEM]" : "[MEM] \(label):"
        LTXDebug.log("\(prefix) active=\(snapshot.activeMemory / (1024*1024))MB peak=\(snapshot.peakMemory / (1024*1024))MB cache=\(snapshot.cacheMemory / (1024*1024))MB")
    }

    /// Get current memory snapshot for comparison
    public static func snapshot() -> Memory.Snapshot {
        Memory.snapshot()
    }

    /// Log memory delta between two snapshots
    public static func logDelta(from start: Memory.Snapshot, label: String) {
        let end = Memory.snapshot()
        let delta = start.delta(end)
        LTXDebug.log("[MEM] \(label) delta: \(delta.description)")
    }

    // MARK: - Phase-Based Cache Limits

    /// The process-wide cache limit found before the first phase override, held
    /// until ``resetCacheLimit()`` puts it back. `nil` = no override in effect.
    private static let savedCacheLimit = OSAllocatedUnfairLock<Int?>(initialState: nil)

    /// Pipeline phases with recommended cache limits
    enum Phase {
        case textEncoding
        case denoising
        case vaeDecode
        case idle

        /// Recommended cache limit in bytes for this phase, `nil` for no override.
        /// Never use 0 to mean "default": MLX reads it as "disable the cache".
        var recommendedCacheLimit: Int? {
            switch self {
            case .textEncoding: return 512 * 1024 * 1024    // 512MB
            case .denoising:    return 2048 * 1024 * 1024   // 2GB
            case .vaeDecode:    return 512 * 1024 * 1024    // 512MB
            case .idle:         return nil                   // Limit in effect before the run
            }
        }
    }

    /// Set cache limit for a specific pipeline phase
    ///
    /// - Parameter phase: The pipeline phase to configure for
    static func setPhase(_ phase: Phase) {
        guard let limit = phase.recommendedCacheLimit else {
            resetCacheLimit()
            return
        }
        savedCacheLimit.withLock { saved in
            if saved == nil { saved = Memory.cacheLimit }
            Memory.cacheLimit = limit
        }
        LTXDebug.log("[MEM] Phase \(phase): cache limit set to \(limit / (1024*1024))MB")
    }

    /// Put back the cache limit that was in effect before the pipeline changed it
    ///
    /// The limit is process-wide, so it belongs to the host app and to any other
    /// MLX model it runs. Does nothing when no phase limit is in effect.
    public static func resetCacheLimit() {
        savedCacheLimit.withLock { saved in
            guard let limit = saved else { return }
            Memory.cacheLimit = limit
            saved = nil
        }
    }
}
