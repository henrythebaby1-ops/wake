// The Mac app: starts Wake's engine, shows the viewer in a window, and stops the engine on quit.
import Cocoa
import WebKit

final class App: NSObject, NSApplicationDelegate, WKUIDelegate, WKNavigationDelegate, WKDownloadDelegate, NSWindowDelegate {
    let engine = Process(), pipe = Pipe()
    var window: NSWindow!, web: WKWebView!, note: NSTextField!, awake: NSObjectProtocol?, tries = 0, log = "", quitting = false
    var port = 8000, phone = 8443

    func applicationDidFinishLaunching(_ n: Notification) {
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1320, height: 840), styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.title = "Wake"; window.minSize = NSSize(width: 720, height: 520); window.center(); window.setFrameAutosaveName("Wake"); window.delegate = self
        note = NSTextField(wrappingLabelWithString: "Starting Wake…"); note.font = .systemFont(ofSize: 18, weight: .medium); note.alignment = .center; note.isSelectable = true
        let box = NSView(); note.translatesAutoresizingMaskIntoConstraints = false; box.addSubview(note)
        NSLayoutConstraint.activate([note.centerXAnchor.constraint(equalTo: box.centerXAnchor), note.centerYAnchor.constraint(equalTo: box.centerYAnchor), note.widthAnchor.constraint(lessThanOrEqualToConstant: 560)])
        window.contentView = box; window.makeKeyAndOrderFront(nil); NSApp.activate(ignoringOtherApps: true)
        port = free(8000); phone = free(8443); start()
    }

    /// First free port at or after `from`, so a second Wake or another program is not in the way.
    func free(_ from: Int) -> Int {
        for p in from..<(from + 50) {
            let s = socket(AF_INET, SOCK_STREAM, 0); defer { close(s) }
            var a = sockaddr_in(); a.sin_family = sa_family_t(AF_INET); a.sin_port = in_port_t(p).bigEndian; a.sin_addr.s_addr = INADDR_ANY
            var on: Int32 = 1; setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &on, socklen_t(MemoryLayout<Int32>.size))
            let ok = withUnsafePointer(to: &a) { $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { Darwin.bind(s, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) } }
            if ok == 0 { return p }
        }
        return from
    }

    func start() {
        let r = Bundle.main.resourceURL!; engine.executableURL = r.appendingPathComponent("python/bin/python3.12")
        engine.arguments = ["-I", "-B", "-m", "wake.server", "--no-open", "--port", "\(port)", "--phone-port", "\(phone)", "--parent", "\(getpid())"]
        engine.standardOutput = pipe; engine.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { h in let s = String(decoding: h.availableData, as: UTF8.self); DispatchQueue.main.async { self.log = String((self.log + s).suffix(4000)) } }
        engine.terminationHandler = { _ in DispatchQueue.main.async { if !self.quitting { self.fail() } } }
        do { try engine.run() } catch { return fail() }
        awake = ProcessInfo.processInfo.beginActivity(options: [.idleSystemSleepDisabled, .idleDisplaySleepDisabled, .userInitiated], reason: "Mapping")
        poll()
    }

    func poll() {
        var q = URLRequest(url: URL(string: "http://localhost:\(port)/")!); q.timeoutInterval = 2
        URLSession.shared.dataTask(with: q) { _, r, _ in DispatchQueue.main.async {
            if (r as? HTTPURLResponse)?.statusCode == 200 { return self.show() }
            self.tries += 1; if self.tries == 20 { self.note.stringValue = "Starting Wake…\nThe first start takes a little longer." }
            if self.engine.isRunning { DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) { self.poll() } }
        } }.resume()
    }

    func show() {
        let c = WKWebViewConfiguration(); c.preferences.setValue(true, forKey: "fullScreenEnabled"); web = WKWebView(frame: .zero, configuration: c)
        web.uiDelegate = self; web.navigationDelegate = self; window.contentView = web; web.load(URLRequest(url: URL(string: "http://localhost:\(port)/")!)); window.makeFirstResponder(web)
    }

    func fail() {
        window.contentView = note.superview; NSLog("%@", log)
        note.stringValue = "Wake stopped.\nQuit and open it again. If it keeps happening, restart your Mac.\n\n" + (log.split(separator: "\n").last.map(String.init) ?? "")
    }

    // only Wake's own pages open here; everything else goes to the browser
    func webView(_ w: WKWebView, decidePolicyFor a: WKNavigationAction, decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        if a.shouldPerformDownload { return decisionHandler(.download) }
        guard let u = a.request.url else { return decisionHandler(.cancel) }
        if u.scheme == "blob" || u.scheme == "about" || (u.host == "localhost" && u.port == port) { return decisionHandler(.allow) }
        if u.scheme == "https" || u.scheme == "http" { NSWorkspace.shared.open(u) }; decisionHandler(.cancel)
    }
    func webView(_ w: WKWebView, createWebViewWith c: WKWebViewConfiguration, for a: WKNavigationAction, windowFeatures f: WKWindowFeatures) -> WKWebView? { if let u = a.request.url, u.scheme == "https" { NSWorkspace.shared.open(u) }; return nil }
    func webView(_ w: WKWebView, navigationAction a: WKNavigationAction, didBecome d: WKDownload) { d.delegate = self }
    func webView(_ w: WKWebView, navigationResponse r: WKNavigationResponse, didBecome d: WKDownload) { d.delegate = self }
    func download(_ d: WKDownload, decideDestinationUsing r: URLResponse, suggestedFilename n: String, completionHandler f: @escaping (URL?) -> Void) {
        let s = NSSavePanel(); s.nameFieldStringValue = n; s.beginSheetModal(for: window) { ok in if ok == .OK, let u = s.url { try? FileManager.default.removeItem(at: u); f(u) } else { f(nil) } }
    }
    func webView(_ w: WKWebView, runOpenPanelWith p: WKOpenPanelParameters, initiatedByFrame f: WKFrameInfo, completionHandler h: @escaping ([URL]?) -> Void) { let o = NSOpenPanel(); o.allowsMultipleSelection = p.allowsMultipleSelection; o.beginSheetModal(for: window) { h($0 == .OK ? o.urls : nil) } }
    func webView(_ w: WKWebView, runJavaScriptConfirmPanelWithMessage m: String, initiatedByFrame f: WKFrameInfo, completionHandler h: @escaping (Bool) -> Void) { let a = NSAlert(); a.messageText = m; a.addButton(withTitle: "OK"); a.addButton(withTitle: "Cancel"); a.beginSheetModal(for: window) { h($0 == .alertFirstButtonReturn) } }

    func applicationShouldTerminateAfterLastWindowClosed(_ a: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ n: Notification) { quitting = true; if engine.isRunning { engine.interrupt(); usleep(300_000); if engine.isRunning { engine.terminate() } } }
}

let app = NSApplication.shared, me = App(); app.delegate = me; app.setActivationPolicy(.regular)
let bar = NSMenu(), first = NSMenuItem(), edit = NSMenuItem(), view = NSMenuItem(); [first, edit, view].forEach(bar.addItem)
let m1 = NSMenu(); m1.addItem(withTitle: "About Wake", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: ""); m1.addItem(.separator()); m1.addItem(withTitle: "Hide Wake", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h"); m1.addItem(withTitle: "Quit Wake", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"); first.submenu = m1
let m2 = NSMenu(title: "Edit"); for (t, s, k) in [("Cut", #selector(NSText.cut(_:)), "x"), ("Copy", #selector(NSText.copy(_:)), "c"), ("Paste", #selector(NSText.paste(_:)), "v"), ("Select All", #selector(NSText.selectAll(_:)), "a")] { m2.addItem(withTitle: t, action: s, keyEquivalent: k) }; edit.submenu = m2
let m3 = NSMenu(title: "View"); let fs = m3.addItem(withTitle: "Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f"); fs.keyEquivalentModifierMask = [.command, .control]; m3.addItem(withTitle: "Reload", action: #selector(WKWebView.reload(_:)), keyEquivalent: "r"); view.submenu = m3
app.mainMenu = bar; app.run()
