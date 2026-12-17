// A SwiftUI dictation screen on the HaasCoreML library (iOS 18+ and macOS 15+): tap the
// mic and speak — with live text phrase by phrase (`LiveSession`: streaming when the model
// supports it, or draft and commit with any model) or offline transcription on stop.
// Supports output modes, custom vocabulary, and on-device voice enrollment.
//
// iOS: add this file and LiveMicrophone.swift to an iOS 18 app depending on HaasCoreML,
// with a converted model directory in the app bundle named "Haas-coreml", and add
// NSMicrophoneUsageDescription to Info.plist.
//
// macOS: run directly from ondevice/coreml/swift:
//     swift run -c release haas-coreml-app ../../../outputs/coreml/Haas-ja-v1.5-fp16

import AVFoundation
import CoreML
import HaasCoreML
import SwiftUI

#if os(iOS)
import UIKit
private let cardBackgroundColor = Color(.secondarySystemBackground)
private let primaryTextColor = Color(.label)
#else
import AppKit
private let cardBackgroundColor = Color(nsColor: .controlBackgroundColor)
private let primaryTextColor = Color(nsColor: .labelColor)
#endif

extension Color {
    static let haasGreen = Color(red: 0xC8 / 255, green: 0xE6 / 255, blue: 0x9C / 255)
    static let haasDeepGreen = Color(red: 0x3D / 255, green: 0x7A / 255, blue: 0x1C / 255)
    static let haasNight = Color(red: 0x14 / 255, green: 0x17 / 255, blue: 0x12 / 255)
}

/// How text appears while speaking.
enum LiveText: String, CaseIterable {
    /// Each phrase is streamed (`LiveMethod.stream`): final text as it is spoken.
    case stream = "Stream"
    /// Draft and commit (`LiveMethod.draft`): a draft while a phrase is spoken, replaced by
    /// a more accurate read of the whole phrase at its pause.
    case draft = "Draft"
    /// No live text: the recording is transcribed when it stops.
    case off = "Off"

    var method: LiveMethod? {
        switch self {
        case .stream: .stream
        case .draft: .draft
        case .off: nil
        }
    }
}

/// The entries of a word list: its lines that are not blank.
private func wordLines(_ text: String) -> [String] {
    text.split(whereSeparator: \.isNewline).map(String.init)
        .filter { !$0.trimmingCharacters(in: .whitespaces).isEmpty }
}

@MainActor
final class TranscribeModel: ObservableObject {
    /// The final text so far.
    @Published var text = ""
    /// The provisional text after it (draft and commit), shown lighter.
    @Published var draft = ""
    @Published var status = "Loading the model…"
    /// Loading progress, 0 to 1; nil once loading has ended.
    @Published var loadProgress: Double? = 0
    @Published var recording = false
    /// The recording is an enrollment (the voice alone), not dictation.
    @Published var enrolling = false
    @Published var recordingStart = Date()
    /// The microphone level over the last moments, newest last, 0 to 1.
    @Published var levels = [Float](repeating: 0, count: 28)
    /// A transcription or an enrollment is running: HaasTranscriber is not thread-safe, so
    /// no new recording starts until it is done.
    @Published var busy = false
    @Published var mode: String?
    @Published var voiceprint: [Float]?
    @Published var followVoice = false
    /// How text appears while speaking; streaming needs a model that supports it.
    @Published var liveText = LiveText.stream
    /// The custom vocabulary, one word per line: "written form=reading,reading".
    @Published var wordList = ""

    private let explicitModelDirectory: URL?
    private let computeUnits: MLComputeUnits
    private var asr: HaasTranscriber?
    private let microphone = LiveMicrophone()
    private var liveTask: Task<Void, Never>?
    private var activeSession: LiveSession?

    init(modelDirectory: URL? = nil, computeUnits: MLComputeUnits? = nil) {
        self.explicitModelDirectory = modelDirectory
        #if os(iOS)
        self.computeUnits = computeUnits ?? .cpuAndNeuralEngine
        #else
        self.computeUnits = computeUnits ?? .cpuAndGPU
        #endif
        microphone.onLevel = { [weak self] level in
            Task { @MainActor in self?.push(level) }
        }
    }

    var ready: Bool { asr != nil }
    var modes: [String] { asr?.modes ?? [] }
    var canEnroll: Bool { asr?.hasSpeakerNetwork ?? false }
    var canUseWords: Bool { asr?.supportsVocabulary ?? false }
    var canStream: Bool { asr?.supportsStreaming ?? false }
    /// The live text choices this model offers.
    var liveChoices: [LiveText] { LiveText.allCases.filter { $0 != .stream || canStream } }

    /// The words of `wordList` (nil when there are none or a line is malformed).
    var vocabulary: Vocabulary? {
        let lines = wordLines(wordList)
        return lines.isEmpty ? nil : try? Vocabulary.parse(lines)
    }
    var level: Float { levels.last ?? 0 }

    func load() async {
        guard asr == nil else { return }
        let dir = explicitModelDirectory ?? Bundle.main.url(forResource: "Haas-coreml", withExtension: nil)
        guard let dir else {
            status = "Pass a Core ML model directory (or bundle Haas-coreml)"
            loadProgress = nil
            return
        }
        let units = self.computeUnits
        do {
            // Load and warm up off the main actor so the window appears immediately and the
            // progress ring animates smoothly.
            let loaded = try await Task.detached(priority: .userInitiated) {
                try await HaasTranscriber.load(directory: dir, computeUnits: units)
            }.value
            #if os(iOS)
            // Every loaded encoder function stays in memory. On an iPhone or iPad with little
            // memory, all offline windows plus the streaming encoder can use enough for iOS to
            // terminate the app, so warm only what the default live text (Stream) uses.
            // Recording releases the kind it does not use (see `toggleRecording`).
            let windows = loaded.supportsStreaming ? [] : loaded.config.windows
            #else
            let windows = loaded.config.windows
            #endif
            let totalSteps = windows.count + (loaded.supportsStreaming ? 1 : 0)
            for (i, window) in windows.enumerated() {
                status = "Loading the model (\(i + 1) of \(totalSteps))…"
                loadProgress = Double(i) / Double(totalSteps)
                try await Task.detached(priority: .userInitiated) {
                    try await loaded.prepare(windows: [window])
                }.value
            }
            if loaded.supportsStreaming {
                status = "Loading streaming encoder (\(totalSteps) of \(totalSteps))…"
                loadProgress = Double(windows.count) / Double(totalSteps)
                try await Task.detached(priority: .userInitiated) {
                    try await loaded.prepare(streaming: true)
                }.value
            } else {
                liveText = .draft
            }
            self.asr = loaded
            mode = loaded.modes.first
            status = "Tap to speak"
        } catch {
            status = "Cannot load the model: \(error)"
        }
        loadProgress = nil
    }

    private func requestMicrophonePermission() async -> Bool {
        #if os(iOS)
        return await AVAudioApplication.requestRecordPermission()
        #else
        switch AVCaptureDevice.authorizationStatus(for: .audio) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .audio)
        default: return false
        }
        #endif
    }

    /// Starts listening, or stops and transcribes/flushes the recording (or computes voiceprint).
    func toggleRecording(enroll: Bool = false) async {
        if recording {
            let audio = microphone.stop()
            #if os(iOS)
            try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
            #endif
            recording = false
            busy = true
            defer { busy = false }
            status = enrolling ? "Computing the voiceprint…" : "Finishing…"
            liveTask?.cancel()
            await liveTask?.value
            liveTask = nil
            if enrolling {
                await computeVoiceprint(audio)
            } else if let session = activeSession {
                activeSession = nil
                await finishLive(session, totalSamples: audio.count)
            } else {
                await transcribe(audio)
            }
            return
        }
        guard let asr, !busy else { return }
        guard await requestMicrophonePermission() else {
            status = "Microphone access is off"
            return
        }
        guard !recording, !busy else { return }
        do {
            #if os(iOS)
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.record, mode: .measurement)
            try session.setAllowHapticsAndSystemSoundsDuringRecording(true)
            try session.setActive(true)
            #endif
            try microphone.start(sampleRate: asr.config.sampleRate)
        } catch {
            status = "Cannot record: \(error)"
            return
        }
        levels = levels.map { _ in 0 }
        recording = true
        recordingStart = Date()
        enrolling = enroll
        #if os(iOS)
        // Keep either the streaming encoder or the offline windows in memory, never both.
        if !enroll {
            let streaming = liveText == .stream
            asr.releaseEncoder(windows: streaming, streaming: !streaming)
        }
        #endif
        if !enroll {
            text = ""
            draft = ""
            if let method = liveText.method {
                do {
                    let session = try LiveSession(
                        transcriber: asr, method: method, mode: mode,
                        speakerEmbedding: followVoice ? voiceprint : nil,
                        vocabulary: vocabulary)
                    activeSession = session
                    liveTask = Task { await transcribeWhileRecording(session) }
                } catch {
                    status = "Live text unavailable: \(error)"
                }
            }
        }
    }

    private func push(_ level: Float) {
        guard recording else { return }
        levels.removeFirst()
        levels.append(level)
    }

    /// Live text (`LiveSession`): pushes each newly arrived audio slice and does the work
    /// it allows (streaming each phrase, or re-reading it as a draft and committing it at its
    /// pause) off the main actor so the waveform stays smooth.
    private func transcribeWhileRecording(_ session: LiveSession) async {
        var pushed = 0
        if session.method == .draft, let asr {
            // Drafts read the offline windows, which may not be loaded (see `load`). Load them
            // here, inside the live task, while the microphone keeps buffering.
            let previous = status
            status = "Loading the model…"
            try? await Task.detached(priority: .userInitiated) { try await asr.prepare() }.value
            if status == "Loading the model…" { status = previous }
        }
        while recording, !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(80))
            guard recording, !Task.isCancelled else { break }
            let fresh = microphone.audioSince(pushed)
            pushed += fresh.count
            let shown: (text: String, draft: String)? = await Task.detached(priority: .userInitiated) {
                do {
                    if !fresh.isEmpty { try session.push(fresh) }
                    while try await session.step() {}
                    return (session.text, session.draft)
                } catch {
                    return nil
                }
            }.value
            // On an error, stop transcribing until the recording stops: the failed phrase
            // is kept, and flush tries it again and reports the error if it persists.
            guard let shown else {
                while recording, !Task.isCancelled { try? await Task.sleep(for: .milliseconds(80)) }
                break
            }
            if recording { (text, draft) = shown }
        }
        let tail = microphone.audioSince(pushed)  // all audio not pushed yet
        if !tail.isEmpty { try? session.push(tail) }
    }

    private func finishLive(_ session: LiveSession, totalSamples: Int) async {
        guard let asr else { return }
        do {
            let start = Date()
            text = try await Task.detached(priority: .userInitiated) {
                try await session.flush()
            }.value
            draft = ""
            let seconds = Double(totalSamples) / Double(asr.config.sampleRate)
            let phrases = session.phrases.count
            status = String(format: "%.1f s of audio, %ld phrase%@ (%@); final text %.2f s after stop",
                            seconds, phrases, phrases == 1 ? "" : "s", session.method.rawValue,
                            Date().timeIntervalSince(start))
        } catch {
            text = session.text  // what was committed before the error
            draft = ""
            status = "Cannot finish the live text: \(error)"
        }
    }

    private func computeVoiceprint(_ audio: [Float]) async {
        guard let asr else { return }
        do {
            voiceprint = try await Task.detached(priority: .userInitiated) {
                try await asr.voiceprint(enrollment: audio)
            }.value
            followVoice = true
            status = "Voice enrolled"
        } catch {
            status = "Cannot enroll: \(error)"
        }
    }

    private func transcribe(_ audio: [Float]) async {
        guard let asr else { return }
        let speaker = followVoice ? voiceprint : nil
        let currentMode = mode
        let currentVocab = vocabulary
        do {
            // The offline windows may not be loaded yet (see `load`): load them before timing.
            #if os(iOS)
            asr.releaseEncoder(windows: false, streaming: true)
            #endif
            status = "Loading the model…"
            try await Task.detached(priority: .userInitiated) { try await asr.prepare() }.value
            status = "Finishing…"
            let start = Date()
            text = try await Task.detached(priority: .userInitiated) {
                try await asr.transcribe(
                    audio, mode: currentMode, speakerEmbedding: speaker, vocabulary: currentVocab)
            }.value
            let seconds = Double(audio.count) / Double(asr.config.sampleRate)
            let elapsed = Date().timeIntervalSince(start)
            status = String(format: "%.1f s of audio in %.2f s (%.1fx RT)",
                            seconds, elapsed, elapsed > 0 ? seconds / elapsed : 0)
        } catch {
            status = "Cannot transcribe: \(error)"
        }
    }
}

struct TranscribeView: View {
    @StateObject private var model: TranscribeModel
    @State private var editingWords = false

    init(modelDirectory: URL? = nil, computeUnits: MLComputeUnits? = nil) {
        _model = StateObject(wrappedValue: TranscribeModel(modelDirectory: modelDirectory, computeUnits: computeUnits))
    }

    var body: some View {
        VStack(spacing: 16) {
            HStack(spacing: 10) {
                if !model.modes.isEmpty {
                    ModePicker(modes: model.modes, selection: $model.mode)
                }
                if model.canUseWords {
                    let count = model.vocabulary?.words.count ?? 0
                    Button { editingWords = true } label: {
                        Label(count > 0 ? "Words (\(count))" : "Words", systemImage: "text.badge.plus")
                            .font(.subheadline.weight(.semibold))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 9)
                            .background(Capsule().fill(count > 0 ? Color.haasGreen : cardBackgroundColor))
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(count > 0 ? Color.haasNight : Color.secondary)
                }
            }
            .disabled(model.recording || model.busy)
            .sheet(isPresented: $editingWords) { WordListEditor(text: $model.wordList) }
            if model.ready {
                HStack {
                    Text("Live text")
                        .font(.subheadline)
                        .foregroundStyle(.secondary)
                    Spacer()
                    ModePicker(
                        modes: model.liveChoices.map(\.rawValue),
                        selection: Binding(
                            get: { model.liveText.rawValue },
                            set: { model.liveText = $0.flatMap(LiveText.init(rawValue:)) ?? .off }))
                        .help("Stream: final text as you speak. Draft: a draft as you speak, "
                              + "then more accurate text at each pause. Off: text when you stop.")
                }
                .disabled(model.recording || model.busy)
            }
            if model.canEnroll {
                HStack {
                    Button("Enroll my voice", systemImage: "person.wave.2") {
                        Task { await model.toggleRecording(enroll: true) }
                    }
                    .disabled(model.recording || model.busy)
                    Spacer()
                    Toggle("Follow my voice", isOn: $model.followVoice)
                        .fixedSize()
                        .disabled(model.voiceprint == nil)
                }
                .font(.subheadline)
                .tint(.haasDeepGreen)
            }
            TranscriptCard(text: model.text, draft: model.draft, recording: model.recording,
                           enrolling: model.enrolling)
            VStack(spacing: 28) {  // room for the mic's halo
                if model.recording {
                    VoiceBar(levels: model.levels, start: model.recordingStart)
                        .transition(.move(edge: .bottom).combined(with: .opacity))
                } else {
                    Text(model.status)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .multilineTextAlignment(.center)
                        .frame(minHeight: 50)
                }
                MicButton(recording: model.recording, level: model.level, progress: model.loadProgress,
                          enabled: model.ready && !model.busy) {
                    Task { await model.toggleRecording() }
                }
            }
            .animation(.spring(duration: 0.35), value: model.recording)
        }
        .padding()
        .task { await model.load() }
    }
}

/// The transcript, its draft in a lighter colour, and a green caret while listening; during
/// an enrollment, what to do instead.
struct TranscriptCard: View {
    var text: String
    var draft = ""
    var recording: Bool
    var enrolling: Bool

    var body: some View {
        ScrollViewReader { reader in
            ScrollView {
                Group {
                    if recording && enrolling {
                        Text("Recording your voice: speak alone for a few seconds, then stop.")
                            .foregroundStyle(.secondary)
                    } else if text.isEmpty && draft.isEmpty {
                        Text(recording ? "Listening…" : "Your words will appear here.")
                            .foregroundStyle(.tertiary)
                    } else {
                        Text(transcript)
                            .textSelection(.enabled)
                    }
                }
                .font(.title3)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(20)
                .id("end")
            }
            .onChange(of: text + draft) { reader.scrollTo("end", anchor: .bottom) }
        }
        .background(RoundedRectangle(cornerRadius: 24).fill(cardBackgroundColor))
        .animation(.easeOut(duration: 0.2), value: text + draft)
    }

    private var transcript: AttributedString {
        var words = AttributedString(text)
        words.foregroundColor = primaryTextColor
        var provisional = AttributedString(draft)
        provisional.foregroundColor = .secondary
        words += provisional
        guard recording else { return words }
        var caret = AttributedString(" ▍")
        caret.foregroundColor = .haasDeepGreen
        return words + caret
    }
}

/// The voice bar while listening: a live waveform of the microphone level and the time.
struct VoiceBar: View {
    var levels: [Float]
    var start: Date

    var body: some View {
        HStack(spacing: 14) {
            Circle().fill(Color.haasGreen).frame(width: 8, height: 8)
                .phaseAnimator([1.0, 0.3]) { dot, opacity in dot.opacity(opacity) }
            HStack(spacing: 3) {
                ForEach(levels.indices, id: \.self) { i in
                    Capsule()
                        .fill(Color.haasGreen.opacity(0.45 + 0.55 * Double(levels[i])))
                        .frame(width: 3, height: 4 + 26 * CGFloat(levels[i]))
                }
            }
            .frame(height: 30)
            .animation(.easeOut(duration: 0.08), value: levels)
            TimelineView(.periodic(from: start, by: 1)) { context in
                let seconds = Int(context.date.timeIntervalSince(start))
                Text(String(format: "%d:%02d", seconds / 60, seconds % 60)).monospacedDigit()
            }
            .font(.footnote.weight(.semibold))
            .foregroundStyle(.white.opacity(0.85))
        }
        .padding(.horizontal, 18)
        .padding(.vertical, 10)
        .background(Capsule().fill(Color.haasNight))
        .overlay(Capsule().stroke(.white.opacity(0.1)))
        .shadow(color: .black.opacity(0.2), radius: 12, y: 4)
    }
}

/// The microphone: a green button whose halo follows the voice, a stop square while
/// listening, and a progress ring while the model loads.
struct MicButton: View {
    var recording: Bool
    var level: Float
    var progress: Double?
    var enabled: Bool
    var action: () -> Void

    var body: some View {
        Button(action: action) {
            ZStack {
                ForEach(0..<3) { ring in
                    Circle()
                        .fill(Color.haasGreen.opacity(recording ? 0.22 - 0.06 * Double(ring) : 0))
                        .scaleEffect(recording ? 1 + CGFloat(level) * (0.25 + 0.25 * CGFloat(ring)) : 1)
                }
                Circle()
                    .fill(enabled || recording ? Color.haasGreen : Color.haasGreen.opacity(0.35))
                    .shadow(color: Color.haasGreen.opacity(recording ? 0.7 : 0.35), radius: recording ? 20 : 10)
                Image(systemName: recording ? "stop.fill" : "mic.fill")
                    .font(.system(size: 30, weight: .semibold))
                    .foregroundStyle(Color.haasNight)
                    .contentTransition(.symbolEffect(.replace))
                if let progress {
                    Circle()
                        .trim(from: 0, to: max(progress, 0.03))
                        .stroke(Color.haasDeepGreen, style: StrokeStyle(lineWidth: 4, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                        .padding(-9)
                }
            }
            .frame(width: 84, height: 84)
            .animation(.easeOut(duration: 0.1), value: level)
            .animation(.easeInOut(duration: 0.3), value: progress)
        }
        .buttonStyle(.plain)
        .disabled(!enabled)
        .sensoryFeedback(.impact(weight: .medium), trigger: recording)
        .accessibilityLabel(recording ? "Stop" : "Record")
    }
}

/// The custom vocabulary: words the model should recognise, one per line.
struct WordListEditor: View {
    @Binding var text: String
    @Environment(\.dismiss) private var dismiss

    private var parsedSummary: (text: String, isError: Bool) {
        let lines = wordLines(text)
        if lines.isEmpty { return ("No custom words set.", false) }
        do {
            let vocab = try Vocabulary.parse(lines)
            let items = vocab.words.map { w in
                w.readings.isEmpty ? w.written : "\(w.written) (\(w.readings.joined(separator: ", ")))"
            }
            return ("Active (\(vocab.words.count)): " + items.joined(separator: " · "), false)
        } catch {
            return ("Invalid entry: \(error)", true)
        }
    }

    var body: some View {
        #if os(iOS)
        NavigationStack {
            editorContent
                .navigationTitle("Custom words")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar { Button("Done") { dismiss() }.tint(.haasDeepGreen) }
        }
        #else
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Custom words").font(.headline)
                Spacer()
                Button("Done") { dismiss() }
                    .keyboardShortcut(.return, modifiers: .command)
                    .tint(.haasDeepGreen)
            }
            editorContent
        }
        .padding()
        .frame(minWidth: 440, minHeight: 320)
        #endif
    }

    private var editorContent: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("One word per line: written form, then optionally \"=\" and comma-separated readings (e.g. Haas=ハース、ハウス)")
                .font(.footnote)
                .foregroundStyle(.secondary)
            TextEditor(text: $text)
                .font(.body.monospaced())
                .autocorrectionDisabled()
                #if os(iOS)
                .textInputAutocapitalization(.never)
                #endif
                .padding(8)
                .frame(minHeight: 150)
                .background(RoundedRectangle(cornerRadius: 12).fill(cardBackgroundColor))
                .overlay(RoundedRectangle(cornerRadius: 12).stroke(Color.secondary.opacity(0.25)))
            let summary = parsedSummary
            Text(summary.text)
                .font(.caption)
                .foregroundStyle(summary.isError ? .red : .secondary)
                .lineLimit(3)
        }
        #if os(iOS)
        .padding()
        #endif
    }
}

/// A compact green switch between a few choices: the model's modes (verbatim, intended),
/// or how text appears while speaking.
struct ModePicker: View {
    var modes: [String]
    @Binding var selection: String?

    var body: some View {
        HStack(spacing: 2) {
            ForEach(modes, id: \.self) { mode in
                Button(mode) { selection = mode }
                    .buttonStyle(.plain)
                    .font(.subheadline.weight(.semibold))
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                    .foregroundStyle(selection == mode ? Color.haasNight : .secondary)
                    .background(Capsule().fill(selection == mode ? Color.haasGreen : .clear))
            }
        }
        .padding(3)
        .background(Capsule().fill(cardBackgroundColor))
        .animation(.easeOut(duration: 0.15), value: selection)
    }
}
