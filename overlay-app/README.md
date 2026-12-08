# CampusCaption Overlay (Windows)

A transparent, click-through window that shows the live captions as floating text, centred on the lecturer's
screen, above PowerPoint or anything else. No title bar, no box, no clicks stolen from the slides.

**For lecturers:** in the CampusCaption console press **Desktop overlay**, then open
`CampusCaptionOverlay-Setup.exe` from your downloads. It installs in a few seconds (no admin rights, Start menu and
desktop shortcut) and shows a confirmation with a sample caption. Start CampusCaption as usual: the overlay finds
the running session by itself and shows the captions like subtitles (white text on a dark box). Settings are in its tray icon (taskbar, bottom right):
show/hide (also **Ctrl+Alt+C**), text size, 1-3 lines, position (bottom / centre / top) and which screen.

It only talks to the CampusCaption server on the same computer (`http://127.0.0.1:8080`). For another address
start it with `"CampusCaption Overlay.exe" --server=http://host:port`.

## Build (developers)

```
overlay-app\build.bat        # npm install, tests, then dist\CampusCaptionOverlay-Setup.exe
```

Needs Node.js. The exe is not committed; once it exists in `overlay-app/dist/` the console offers it as a download.
`npm start` runs it from source, `npm test` runs the unit tests.
Self-test without a human: `dist\win-unpacked\CampusCaption Overlay.exe --selftest=<folder>` writes a screenshot and a report.json.

The installer is not signed, so Windows SmartScreen may ask once ("More info", "Run anyway").
