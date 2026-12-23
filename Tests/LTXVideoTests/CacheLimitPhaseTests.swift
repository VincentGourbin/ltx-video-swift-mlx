//
//  CacheLimitPhaseTests.swift
//  ltx-video-swift-mlx
//

import Testing
@preconcurrency import MLX
@testable import LTXVideo

// Memory.cacheLimit is process-wide, hence a single serialized suite.
@Suite("Phase cache limits", .serialized)
struct CacheLimitPhaseTests {
    private func withHostLimit(_ limit: Int, _ body: () -> Void) {
        let original = Memory.cacheLimit
        defer { Memory.cacheLimit = original }
        Memory.cacheLimit = limit
        body()
    }

    @Test func resetRestoresTheHostLimitAfterSeveralPhases() {
        let host = 3 << 30
        withHostLimit(host) {
            LTXMemoryManager.setPhase(.denoising)
            LTXMemoryManager.setPhase(.vaeDecode)
            #expect(Memory.cacheLimit == 512 << 20)
            LTXMemoryManager.resetCacheLimit()
            #expect(Memory.cacheLimit == host)
        }
    }

    @Test func idlePhaseRestoresInsteadOfDisablingTheCache() {
        let host = 3 << 30
        withHostLimit(host) {
            LTXMemoryManager.setPhase(.vaeDecode)
            LTXMemoryManager.setPhase(.idle)
            #expect(Memory.cacheLimit == host)
        }
    }

    @Test func resetWithoutAPhaseLeavesTheLimitAlone() {
        let host = 3 << 30
        withHostLimit(host) {
            LTXMemoryManager.resetCacheLimit()
            #expect(Memory.cacheLimit == host)
        }
    }
}
