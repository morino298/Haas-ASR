import CoreML
import CryptoKit
import Foundation

/// Finds a model directory's compiled Core ML models.
///
/// A directory may hold `<name>.mlmodelc` (compiled ahead, e.g. by Xcode or `convert.py
/// --compile`) or `<name>.mlpackage`. A package is compiled once on this device and kept in
/// the caches directory, keyed by its path and modification date, so later loads skip the
/// compilation. An entry whose package is gone or has changed (an app's bundle moves with
/// each install or update) is removed when a new entry is added.
enum ModelStore {
    /// The file in each cache entry that records the package it was compiled from.
    static let sourceFile = "source"

    static func compiledModel(named name: String, in directory: URL) async throws -> URL {
        let fm = FileManager.default
        let compiled = directory.appendingPathComponent("\(name).mlmodelc")
        if fm.fileExists(atPath: compiled.path) { return compiled }
        let package = directory.appendingPathComponent("\(name).mlpackage")
        guard fm.fileExists(atPath: package.path) else {
            throw HaasError.missingFile("\(name).mlmodelc or \(name).mlpackage in \(directory.path)")
        }
        let root = try fm.url(for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
            .appendingPathComponent("HaasCoreML", isDirectory: true)
        let stamp = sourceStamp(of: package)
        let key = SHA256.hash(data: Data(stamp.utf8)).prefix(12).map { String(format: "%02x", $0) }.joined()
        let entry = root.appendingPathComponent(key, isDirectory: true)
        let cached = entry.appendingPathComponent("\(name).mlmodelc")
        if fm.fileExists(atPath: cached.path) { return cached }
        removeStaleEntries(in: root)
        do {
            try fm.createDirectory(at: entry, withIntermediateDirectories: true)
            try stamp.write(to: entry.appendingPathComponent(sourceFile), atomically: true, encoding: .utf8)
            let temporary = try await MLModel.compileModel(at: package)
            try? fm.removeItem(at: cached)
            try fm.moveItem(at: temporary, to: cached)
            return cached
        } catch {
            try? fm.removeItem(at: entry)  // nothing usable, and no record to clean it up later
            throw loadFailed("cannot compile \(package.lastPathComponent)", error)
        }
    }

    /// `<path>|<modification date>` of a package: what a cache entry was compiled from.
    static func sourceStamp(of package: URL) -> String {
        let modified = (try? FileManager.default.attributesOfItem(atPath: package.path)[.modificationDate] as? Date)?
            .timeIntervalSince1970 ?? 0
        return "\(package.standardizedFileURL.path)|\(modified)"
    }

    /// Removes the cache entries in `root` whose package is gone or has changed since it was
    /// compiled; entries without a record of their package are kept.
    static func removeStaleEntries(in root: URL) {
        let fm = FileManager.default
        for name in (try? fm.contentsOfDirectory(atPath: root.path)) ?? [] {
            let entry = root.appendingPathComponent(name)
            guard let stamp = try? String(contentsOf: entry.appendingPathComponent(sourceFile), encoding: .utf8),
                  let bar = stamp.lastIndex(of: "|")
            else { continue }
            let package = URL(fileURLWithPath: String(stamp[..<bar]))
            if !fm.fileExists(atPath: package.path) || sourceStamp(of: package) != stamp {
                try? fm.removeItem(at: entry)
            }
        }
    }

    /// A compiled model, or one function of a multifunction one.
    static func load(_ url: URL, function: String? = nil, computeUnits: MLComputeUnits) async throws -> MLModel {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = computeUnits
        configuration.functionName = function
        do {
            return try await MLModel.load(contentsOf: url, configuration: configuration)
        } catch {
            let name = url.deletingPathExtension().lastPathComponent + (function.map { " (\($0))" } ?? "")
            throw loadFailed("cannot load \(name)", error)
        }
    }

    /// `HaasError.loadFailed` for `error`, with its domain and code and the free storage:
    /// Core ML writes a model's device-specific form to storage the first time it loads it,
    /// and when storage runs short the error it reports names another cause (the same error
    /// can have other causes, so the figure is a hint, not a diagnosis). A cancellation
    /// is passed on as it is.
    static func loadFailed(_ what: String, _ error: Error) -> Error {
        if error is CancellationError { return error }
        let ns = error as NSError
        var message = "\(what): \(ns.localizedDescription) [\(ns.domain) \(ns.code)]"
        let home = URL(fileURLWithPath: NSHomeDirectory())
        if let free = try? home.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            .volumeAvailableCapacityForImportantUsage
        {
            message += String(format: " (%.1f GB of storage free; a first load can fail when storage runs short)",
                              Double(free) / 1e9)
        }
        return HaasError.loadFailed(message)
    }
}
