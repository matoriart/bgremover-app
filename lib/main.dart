import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';
import 'package:gal/gal.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';

void main() => runApp(MaterialApp(
      title: 'BG Remover',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(colorSchemeSeed: Colors.indigo, useMaterial3: true),
      home: const HomePage(),
    ));

class Model {
  const Model(this.label, this.asset, this.size, this.std);
  final String label, asset;
  final int size;
  final List<double> std;
}

const models = [
  Model('Anime', 'assets/models/isnet-anime.onnx', 1024, [1, 1, 1]),
  Model('Fast', 'assets/models/u2netp.onnx', 320, [0.229, 0.224, 0.225]),
];

img.Image _decode(Uint8List bytes) {
  final decoded = img.decodeImage(bytes);
  if (decoded == null) throw Exception('Unsupported image format');
  return img.bakeOrientation(decoded).convert(format: img.Format.uint8, numChannels: 4);
}

/// Picture -> normalized [1, 3, size, size] tensor.
Float32List _prepare((img.Image, int, List<double>) job) {
  final (picture, size, std) = job;
  final small = img.copyResize(picture,
      width: size, height: size, interpolation: img.Interpolation.linear);
  var top = 1.0;
  for (final p in small) {
    top = max(top, max(p.r, max(p.g, p.b)).toDouble());
  }
  const mean = [0.485, 0.456, 0.406];
  final data = Float32List(3 * size * size);
  var i = 0;
  for (final p in small) {
    data[i] = (p.r / top - mean[0]) / std[0];
    data[size * size + i] = (p.g / top - mean[1]) / std[1];
    data[2 * size * size + i] = (p.b / top - mean[2]) / std[2];
    i++;
  }
  return data;
}

/// Model output -> transparency of the original picture, as PNG bytes.
Uint8List _cutOut((img.Image, List<double>, int) job) {
  final (picture, values, size) = job;
  var low = values.first, high = values.first;
  for (final v in values) {
    low = min(low, v);
    high = max(high, v);
  }
  final range = max(high - low, 1e-6);
  final small = img.Image(width: size, height: size, numChannels: 1);
  for (var y = 0; y < size; y++) {
    for (var x = 0; x < size; x++) {
      small.setPixelR(x, y, ((values[y * size + x] - low) / range * 255).round());
    }
  }
  final mask = img.copyResize(small,
      width: picture.width, height: picture.height, interpolation: img.Interpolation.linear);
  final result = picture.clone();
  for (final p in result) {
    p.a = p.a * mask.getPixel(p.x, p.y).r / 255;
  }
  return img.encodePng(result, level: 1);
}

class HomePage extends StatefulWidget {
  const HomePage({super.key});
  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final runtime = OnnxRuntime();
  OrtSession? session;
  String? loaded; // which model and processor the session was built for
  Uint8List? original, result;
  var model = models.first;
  var accelerate = false;
  var busy = false;
  var status = 'Choose a picture to start';

  @override
  void dispose() {
    session?.close();
    super.dispose();
  }

  Future<OrtSession> _load(bool fast) async {
    final key = '${model.asset} $fast';
    if (loaded != key) {
      await session?.close();
      session = null;
      loaded = null;
      session = await runtime.createSessionFromAsset(model.asset,
          options: OrtSessionOptions(
            intraOpNumThreads: 4,
            providers: [if (fast) OrtProvider.NNAPI, OrtProvider.CPU],
          ));
      loaded = key;
    }
    return session!;
  }

  Future<List<double>> _infer(Float32List data, bool fast) async {
    final current = await _load(fast);
    final input = await OrtValue.fromList(data, [1, 3, model.size, model.size]);
    final outputs = await current.run({current.inputNames.first: input});
    final values = await outputs[current.outputNames.first]!.asFlattenedList();
    await input.dispose();
    for (final value in outputs.values) {
      await value.dispose();
    }
    return values.map((v) => (v as num).toDouble()).toList();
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
      final picture = await compute(_decode, original!);
      final data = await compute(_prepare, (picture, model.size, model.std));
      var used = accelerate ? 'NNAPI + CPU' : 'CPU';
      List<double> values;
      try {
        values = await _infer(data, accelerate);
      } catch (_) {
        if (!accelerate) rethrow;
        used = 'CPU (accelerator failed)';
        values = await _infer(data, false);
      }
      final png = await compute(_cutOut, (picture, values, model.size));
      setState(() {
        result = png;
        status = 'Done in ${watch.elapsed.inSeconds}s using $used';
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
            SegmentedButton<Model>(
              segments: [
                for (final m in models) ButtonSegment(value: m, label: Text(m.label)),
              ],
              selected: {model},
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
