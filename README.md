# HANDPAN PURE — Neural Lab v0.1.0

Windows x64 Forschungsanwendung für neuronale Handpan-/Noise-Quellentrennung. **Kein VST3 und noch kein validierter Handpan-spezifischer KI-Algorithmus.**

## Windows-Build über GitHub

1. ZIP entpacken. Neues privates GitHub-Repository `handpan-neural-lab` anlegen (optional ohne README initialisieren).
2. Den **Inhalt** des entpackten Ordners in das Repository übernehmen, inklusive `.github/workflows/windows.yml` und `.github/workflows/model-test.yml`. GitHub benötigt diese Dateien am Repository-Root. Mit Git (PowerShell im entpackten Projektordner):

```powershell
git init
git add .
git commit -m "Neural Lab v0.1.0"
git branch -M main
git remote add origin https://github.com/DEIN-NAME/handpan-neural-lab.git
git push -u origin main
```

3. GitHub → Actions → Windows Neural Lab → neuesten Lauf öffnen. Bei einem erfolgreichen Build unten unter Artifacts `HandpanPureNeuralLab-Windows-x64` herunterladen. Alternativ: Run workflow (manuell). Das äußere GitHub-Archiv und das enthaltene Windows-ZIP entpacken. Den vollständigen Programmordner behalten, nicht nur die EXE kopieren.
4. `HandpanPureNeuralLab.exe` starten. Einmalig `KI-Engine installieren / prüfen` anklicken. Die mitgelieferte uv-EXE installiert eine private Python-3.11-Umgebung, PyTorch, Audio Separator und FFmpeg in `%LOCALAPPDATA%\HandpanPureNeuralLab`. Keine Administratorrechte vorgesehen. Internet erforderlich, mehrere GB freier Speicher empfohlen (mindestens 10 GB). Bei Problemen Log lesen; falls die Umgebung beschädigt ist, Programm schließen und nur `runtime-0.1` im Datenordner löschen. Modelle sind getrennt gespeichert. Microsoft Visual C++ Redistributable x64 kann je nach Windows erforderlich sein.
5. Die beiden Modelle werden erst beim ersten Einsatz automatisch heruntergeladen (~900 MB je Modell). Keine Modelle oder privaten Aufnahmen in GitHub hochladen. Bei weiteren Läufen werden die Dateien aus dem lokalen Modellcache genutzt; die Bibliothek kann bei Modellinitialisierung je nach Version zusätzliche Metadaten abrufen. Eine komplett netzwerkfreie Erstausführung ist nicht möglich.

## Erster Hörtest

- Original-WAV öffnen, Startzeit und Dauer wählen (Standard 20 Sekunden; 0 = Rest). CPU ist Standard; Auto versucht CUDA, sofern die installierte Torch-Distribution und NVIDIA-GPU/Driver es unterstützen. Das Standardpaket garantiert keine CUDA-Beschleunigung. CPU-Inferenz kann besonders auf älteren Rechnern sehr lange dauern.
- `Normal` oder `Aggressive` wählen, oder `Beide` für einen Vergleich. Stressmodus ist standardmäßig aktiv (Threshold -32 dBFS, Ratio 6:1, Attack 1 ms, Release 120 ms, Lookahead 5 ms, Makeup +24 dB). Der Kompressor ist ein experimenteller stereo-verlinkter Block-Peak-Kompressor, kein Studio-Kompressor. Eine gemeinsame statische Schutzabsenkung verhindert Übersteuerung und wird protokolliert; dadurch kann die tatsächliche Makeup-Anhebung geringer sein. Für reine Aufnahmebearbeitung Stress deaktivieren.
- `STEMS TRENNEN`. Log und Abbrechen sind verfügbar. Die Engine verarbeitet die Aufnahme lokal; keine Audiodatei wird durch die Anwendung an einen Online-Dienst gesendet.
- Auswahl `Original` (Ausschnitt ohne Kompressor), `Input` (tatsächlicher Modelleingang), `Normal · Handpan`, `Normal · Noise` und entsprechend Aggressive. A/B wechselt zwischen Input und bereinigtem Stem am selben Sample-Index; Umschaltung ohne Crossfade, kurze Klicks sind möglich. Loop wiederholt den gesamten geladenen Ausschnitt. Bei Modellwechsel werden beide Varianten auf genau denselben Eingang bezogen.
- Cancellation 0 % = Input; 100 % = vollständige geschätzte Störsignal-Subtraktion. Noise-Monitor zeigt immer das vollständige Differenzsignal unabhängig vom Regler. Monitorpegel beeinflusst ausschließlich Wiedergabe (Start -12 dB). Hohe Monitorpegel können bei lauten Passagen clippen; leise starten.
- Export: Original, Eingang, geschätzter Handpan-Stem, Noise-Stem, gewählter Mix und JSON-Messwerte je Modell, 32 Bit Float in Original-Abtastrate. Keine individuelle Normalisierung der exportierten Stems durch das Lab. Floatdateien können ggf. oberhalb 0 dBFS liegen.

## Technischer Ansatz

Audio Separator 0.49.1 lädt die öffentlich gelisteten Aufr33-Modelle und liefert den `Dry`- bzw. eindeutig als sauber identifizierten Stem. Unbekannte Stem-Bezeichnungen lösen einen Fehler aus statt willkürlich Musik/Rauschen zu vertauschen. Der Eingang wird auf 44.1 kHz konvertiert und bei Bedarf gemeinsam skaliert; der Modelloutput muss exakt zur Eingangslänge passen. Der aus dem Modelloutput abgeleitete Residual-Stem wird auf die Original-Abtastrate gebracht und vom Originalsignal subtrahiert. Damit bleibt oberhalb der Modell-Nyquistfrequenz das Original weitgehend erhalten (einschließlich dort enthaltenen Rauschens). Intern kann die Bibliothek zusätzliche Modellverarbeitung anwenden. Keine Behauptung perfekter Phasentreue oder Instrumentenerhaltung. Ein Modellfehler kann Musik in den Noise-Stem verschieben. Die beiden Stems ergeben das tatsächliche Modelleingangssignal bei 100 % Cancellation innerhalb Float-Rundungsfehlern.

Die gemessene Ruheabsenkung bezieht sich auf die leisesten 10 % der 100-ms-Blöcke im Input (dieselben Zeitabschnitte im Output). Sie ist **kein SNR-Nachweis**, da leise Handpan-Töne in diesen Fenstern liegen können. Der Nulltest beweist nur korrekte algebraische Rekombination. Die Modelle wurden nicht eigens auf Handpans trainiert. Für die spätere Optimierung: Noise-Stem abhören, Ausklingphasen und Transienten kontrollieren, echte saubere Referenzen mit bekannten Noise-Mischungen testen.

## Entwicklung und Tests

Lokal: Python 3.11, `python -m pip install -r requirements-ui.txt`, uv verfügbar machen, `python app.py`. Tests: `python -m unittest discover -s tests -v`. Syntax: `python -m py_compile app.py dsp.py backend.py`.

GitHub-Workflow `RoFormer online integration test` separat manuell starten, um Normal mit einer synthetischen Stereoaufnahme und bekannten Rauschanteilen tatsächlich laufen zu lassen. Er lädt die echte KI und schreibt SNR vor/nach in den Log. Der Integrationstest prüft Form, Endlichkeit und Nulltest, nicht eine garantierte Verbesserung des SNR. Die Standard-Build-Pipeline testet den DSP und die Startfähigkeit der gepackten EXE ohne Modell-Download.

Stand bei Erstellung: Offline-DSP-Tests und Python-Syntax lokal geprüft; Windows-Paket, PortAudio-Geräteausgabe, Download und neuronale Inferenz in der Zielumgebung noch nicht ausgeführt. GitHub-Actions müssen im eigenen Repository erstmals laufen. Keine RX-Vergleichsmessung. Keine kostenpflichtigen KI-APIs; GitHub-Kontingente beachten. Siehe THIRD_PARTY.md für Lizenzen und Herkunft.
