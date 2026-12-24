// QuantizeTransformerBlocksTests.swift - Only the transformer blocks are quantized
// Copyright 2025

import MLX
import MLXNN
import Testing

@testable import LTXVideo

@Suite("Transformer block quantization", .serialized)
struct QuantizeTransformerBlocksTests {
    private static let config = LTXTransformerConfig(
        numLayers: 2, numAttentionHeads: 2, attentionHeadDim: 64)

    private func check(_ model: Module, _ quantization: TransformerQuantization) {
        func linears() -> [String] {
            model.leafModules().flattened().filter { $0.1 is Linear }.map(\.0)
        }
        let before = Set(linears())
        quantizeTransformerBlocks(of: model, with: quantization)

        let quantized = Set(
            model.leafModules().flattened().filter { $0.1 is QuantizedLinear }.map(\.0))
        #expect(quantized == before.filter { $0.hasPrefix("transformer_blocks.") })
        #expect(!quantized.isEmpty)
        #expect(before.contains("adaln_single.emb.linear_1"))
        #expect(!quantized.contains("adaln_single.emb.linear_1"))
    }

    @Test("Video transformer", arguments: [TransformerQuantization.qint8, .int4])
    func video(quantization: TransformerQuantization) {
        check(LTXTransformer(config: Self.config), quantization)
    }

    @Test("Dual video/audio transformer", arguments: [TransformerQuantization.qint8, .int4])
    func dual(quantization: TransformerQuantization) {
        check(LTX2Transformer(config: Self.config, ropeType: .split), quantization)
    }
}
