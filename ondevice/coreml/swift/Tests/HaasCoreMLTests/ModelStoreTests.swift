import Foundation
import Testing

@testable import HaasCoreML

@Test func cacheEntriesOfAGoneOrChangedPackageAreRemoved() throws {
    let fm = FileManager.default
    let base = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? fm.removeItem(at: base) }
    let root = base.appendingPathComponent("cache")
    let package = base.appendingPathComponent("a|b/encoder.mlpackage")  // '|' also separates the stamp
    try fm.createDirectory(at: package, withIntermediateDirectories: true)

    func entry(_ name: String, stamp: String?) throws -> URL {
        let dir = root.appendingPathComponent(name)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        try stamp?.write(to: dir.appendingPathComponent(ModelStore.sourceFile), atomically: true, encoding: .utf8)
        return dir
    }
    let current = try entry("current", stamp: ModelStore.sourceStamp(of: package))
    let gone = try entry("gone", stamp: "\(base.path)/previous-install/encoder.mlpackage|1000.0")
    let changed = try entry("changed", stamp: "\(package.standardizedFileURL.path)|1000.0")
    let unrecorded = try entry("unrecorded", stamp: nil)

    ModelStore.removeStaleEntries(in: root)

    #expect(fm.fileExists(atPath: current.path))
    #expect(!fm.fileExists(atPath: gone.path))
    #expect(!fm.fileExists(atPath: changed.path))
    #expect(fm.fileExists(atPath: unrecorded.path))
}

@Test func aFailedLoadNamesTheModelAndTheFreeStorage() async {
    let missing = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString)/encoder.mlmodelc")
    do {
        _ = try await ModelStore.load(missing, function: "window_512", computeUnits: .cpuOnly)
        Issue.record("loading a missing model succeeded")
    } catch HaasError.loadFailed(let message) {
        #expect(message.hasPrefix("cannot load encoder (window_512): "))
        #expect(message.contains("GB of storage free"))
    } catch {
        Issue.record("expected HaasError.loadFailed, got \(error)")
    }
}

@Test func aCancellationIsPassedOn() {
    #expect(ModelStore.loadFailed("cannot load encoder", CancellationError()) is CancellationError)
}
