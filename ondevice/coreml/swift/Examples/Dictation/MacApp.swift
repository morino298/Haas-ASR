#if os(macOS)
import AppKit
import CoreML
import Foundation
import HaasCoreML
import SwiftUI

/// Runnable macOS launcher for `TranscribeView` (uses `NSWindow` + `NSHostingController` so a
/// bare SwiftPM executable opens a foreground window reliably without an `.app` bundle):
///
///     swift run -c release haas-coreml-app ../../../outputs/coreml/Haas-ja-v1.5-fp16
///
/// Optional flags: `--compute-units all|cpuAndNeuralEngine|cpuAndGPU|cpuOnly`. Without a
/// model directory argument, the environment variable `HAAS_COREML_MODEL` names it (for
/// launching from Xcode, whose scheme sets environment variables).
@main
enum HaasCoreMLApp {
    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        var dir: URL?
        var units: MLComputeUnits = .cpuAndGPU
        var i = 0
        while i < args.count {
            if args[i] == "--compute-units" {
                guard i + 1 < args.count, let u = try? HaasTranscriber.computeUnits(named: args[i + 1]) else {
                    FileHandle.standardError.write(Data("Invalid --compute-units value\n".utf8))
                    Foundation.exit(2)
                }
                units = u
                i += 2
            } else if args[i].hasPrefix("-") {
                FileHandle.standardError.write(Data("Unknown option: \(args[i])\n".utf8))
                Foundation.exit(2)
            } else if dir == nil {
                dir = URL(fileURLWithPath: args[i]).standardizedFileURL
                i += 1
            } else {
                FileHandle.standardError.write(Data("Unexpected argument: \(args[i])\n".utf8))
                Foundation.exit(2)
            }
        }
        if dir == nil, let env = ProcessInfo.processInfo.environment["HAAS_COREML_MODEL"], !env.isEmpty {
            dir = URL(fileURLWithPath: env).standardizedFileURL
        }

        let app = NSApplication.shared
        app.setActivationPolicy(.regular)
        app.mainMenu = makeMainMenu()
        let delegate = WindowDelegate(modelDirectory: dir, computeUnits: units)
        app.delegate = delegate
        app.run()
    }
}

@MainActor
private func makeMainMenu() -> NSMenu {
    let main = NSMenu()
    let appItem = NSMenuItem()
    let appMenu = NSMenu()
    appMenu.addItem(withTitle: "Quit Haas Core ML", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
    appItem.submenu = appMenu
    main.addItem(appItem)

    let editItem = NSMenuItem()
    let editMenu = NSMenu(title: "Edit")
    editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
    editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
    editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
    editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
    editItem.submenu = editMenu
    main.addItem(editItem)
    return main
}

@MainActor
private final class WindowDelegate: NSObject, NSApplicationDelegate {
    private let modelDirectory: URL?
    private let computeUnits: MLComputeUnits
    private var window: NSWindow?

    init(modelDirectory: URL?, computeUnits: MLComputeUnits) {
        self.modelDirectory = modelDirectory
        self.computeUnits = computeUnits
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let root = TranscribeView(modelDirectory: modelDirectory, computeUnits: computeUnits)
            .frame(minWidth: 420, idealWidth: 480, minHeight: 540, idealHeight: 620)
        let hosting = NSHostingController(rootView: root)
        let win = NSWindow(contentViewController: hosting)
        win.title = "Haas Core ML"
        win.styleMask = [.titled, .closable, .miniaturizable, .resizable]
        win.setContentSize(NSSize(width: 480, height: 620))
        win.center()
        win.makeKeyAndOrderFront(nil)
        self.window = win
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}
#elseif os(iOS)
import SwiftUI

@main
struct HaasCoreMLiOSApp: App {
    var body: some Scene {
        WindowGroup {
            TranscribeView()
        }
    }
}
#endif
