import 'dart:io';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:gal/gal.dart';
import 'package:image_picker/image_picker.dart';
import 'package:path_provider/path_provider.dart';

import 'src/rust/api/bg.dart';
import 'src/rust/frb_generated.dart';

Future<void> main() async {
  await RustLib.init();
  runApp(MaterialApp(
      title: 'BG Remover',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(colorSchemeSeed: Colors.indigo, useMaterial3: true),
      home: const HomePage(),
    ));
}

class Model {
  const Model(this.label, this.asset, this.size, this.imagenetStd);
  final String label, asset;
  final int size;
  final bool imagenetStd;
}

const models = [
  Model('BEN2', 'assets/models/ben2.onnx', 1024, false),
];

class HomePage extends StatefulWidget {
  const HomePage({super.key});
  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  Uint8List? original, result;
  var model = models.first;
  var accelerate = false;
  var busy = false;
  var status = 'Choose a picture to start';

  /// Rust needs a real file, so copy the model out of the APK once.
  Future<String> _modelFile(Model m) async {
    final folder = await getApplicationSupportDirectory();
    final file = File('${folder.path}/${m.asset.split('/').last}');
    if (await file.exists()) return file.path;
    final data = await rootBundle.load(m.asset);
    final part = File('${file.path}.part');
    await part.writeAsBytes(
        data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
        flush: true);
    await part.rename(file.path); // only a complete copy gets the real name
    return file.path;
  }

  Future<void> _pick() async {
    final file = await ImagePicker()
        .pickImage(source: ImageSource.gallery, maxWidth: 2560, maxHeight: 2560);
    if (file == null) return;
    final bytes = await file.readAsBytes();
    setState(() {
      original = bytes;
      result = null;
    });
    await _process();
  }

  Future<void> _process() async {
    if (original == null || busy) return;
    final watch = Stopwatch()..start();
    setState(() {
      busy = true;
      status = 'Removing background...';
    });
    try {
      final output = await removeBackground(
        image: original!,
        modelPath: await _modelFile(model),
        size: model.size,
        imagenetStd: model.imagenetStd,
        accelerate: accelerate,
      );
      setState(() {
        result = output.png;
        status = 'Done in ${watch.elapsed.inSeconds}s using ${output.used}';
      });
    } catch (error) {
      setState(() => status = 'Failed: $error');
    } finally {
      setState(() => busy = false);
    }
  }

  Future<void> _save() async {
    try {
      await Gal.putImageBytes(result!, name: 'nobg_${DateTime.now().millisecondsSinceEpoch}');
      setState(() => status = 'Saved to your gallery');
    } catch (error) {
      setState(() => status = 'Could not save: $error');
    }
  }

  @override
  Widget build(BuildContext context) {
    final shown = result ?? original;
    return Scaffold(
      appBar: AppBar(title: const Text('BG Remover'), centerTitle: true),
      body: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: Column(children: [
            if (models.length > 1) SegmentedButton<Model>(
              segments: [
                for (final m in models) ButtonSegment(value: m, label: Text(m.label)),
              ],
              selected: {model},
              showSelectedIcon: false, // leaves room for the choices
              onSelectionChanged: busy ? null : (s) => setState(() => model = s.first),
            ),
            SwitchListTile(
              title: const Text('Try GPU / AI accelerator'),
              subtitle: const Text('Uses Android NNAPI; the CPU does the rest'),
              value: accelerate,
              onChanged: busy ? null : (v) => setState(() => accelerate = v),
            ),
            Expanded(
              child: Card(
                color: Colors.grey.shade400, // shows where the picture is transparent
                clipBehavior: Clip.antiAlias,
                child: Center(
                  child: shown == null
                      ? const Icon(Icons.image_outlined, size: 72, color: Colors.white)
                      : InteractiveViewer(child: Image.memory(shown, gaplessPlayback: true)),
                ),
              ),
            ),
            if (busy) const LinearProgressIndicator(),
            Padding(padding: const EdgeInsets.all(8), child: Text(status)),
            Row(mainAxisAlignment: MainAxisAlignment.spaceEvenly, children: [
              FilledButton.icon(
                  onPressed: busy ? null : _pick,
                  icon: const Icon(Icons.photo),
                  label: const Text('Pick')),
              OutlinedButton.icon(
                  onPressed: busy || original == null ? null : _process,
                  icon: const Icon(Icons.refresh),
                  label: const Text('Retry')),
              OutlinedButton.icon(
                  onPressed: busy || result == null ? null : _save,
                  icon: const Icon(Icons.download),
                  label: const Text('Save')),
            ]),
          ]),
        ),
      ),
    );
  }
}