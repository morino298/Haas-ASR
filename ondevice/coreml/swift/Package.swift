// swift-tools-version:6.0
import PackageDescription

let package = Package(
    name: "HaasCoreML",
    // Multifunction Core ML models (one encoder function per input window) need
    // macOS 15 / iOS 18.
    platforms: [.macOS(.v15), .iOS(.v18)],
    products: [
        .library(name: "HaasCoreML", targets: ["HaasCoreML"]),
        .executable(name: "haas-coreml", targets: ["haas-coreml"]),
        .executable(name: "haas-coreml-app", targets: ["haas-coreml-app"]),
    ],
    targets: [
        // The privacy manifest declares the file-date read (the compiled-model cache key)
        // and the free-storage read (load errors), as App Store apps must.
        .target(
            name: "HaasCoreML",
            resources: [.copy("PrivacyInfo.xcprivacy")]
        ),
        .executableTarget(name: "haas-coreml", dependencies: ["HaasCoreML"]),
        .executableTarget(
            name: "haas-coreml-app",
            dependencies: ["HaasCoreML"],
            path: "Examples/Dictation"
        ),
        .testTarget(name: "HaasCoreMLTests", dependencies: ["HaasCoreML"]),
    ],
    swiftLanguageModes: [.v5]
)
