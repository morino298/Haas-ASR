import HaasCoreML
import Testing

private func unit(_ dimension: Int) -> [Float] {
    let v = (0..<dimension).map { Float($0 % 7) - 3 }
    let norm = v.reduce(Float(0)) { $0 + $1 * $1 }.squareRoot()
    return v.map { $0 / norm }
}

@Test func unitVoiceprintIsUsedAsGiven() throws {
    let v = unit(192)
    #expect(try checkVoiceprint(v, dimension: 192) == v)
    // Within haas_asr's tolerance, still as given (not re-normalised).
    let nearly = v.map { $0 * 1.0005 }
    #expect(try checkVoiceprint(nearly, dimension: 192) == nearly)
}

@Test func nonUnitVoiceprintIsRefused() {
    for scale: Float in [1.01, 0.99, 2, 0, .nan] {
        #expect(throws: HaasError.self) { try checkVoiceprint(unit(192).map { $0 * scale }, dimension: 192) }
    }
}

@Test func wrongSizeOrNoConditioningIsRefused() {
    #expect(throws: HaasError.self) { try checkVoiceprint(unit(128), dimension: 192) }
    #expect(throws: HaasError.self) { try checkVoiceprint(unit(192), dimension: nil) }
}
