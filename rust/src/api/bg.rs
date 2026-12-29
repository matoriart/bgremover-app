//! Image processing and AI inference. Flutter only draws the screen.
use std::io::Cursor;
use std::sync::Mutex;

use anyhow::{anyhow, Result};
use image::imageops::{self, FilterType};
use image::{DynamicImage, GrayImage, ImageDecoder, ImageReader, Luma, RgbaImage};
use ort::session::Session;
use ort::value::Tensor;

pub struct CutOut {
    pub png: Vec<u8>,
    pub used: String,
}

/// ONNX Runtime status and the last loaded model (kept so Retry is fast).
struct Engine {
    started: bool,
    session: Option<(String, Session)>,
}

static ENGINE: Mutex<Engine> = Mutex::new(Engine {
    started: false,
    session: None,
});

fn text<E: std::fmt::Display>(error: E) -> anyhow::Error {
    anyhow!(error.to_string())
}

fn load(path: &str, accelerate: bool) -> Result<Session> {
    let mut builder = Session::builder()
        .map_err(text)?
        .with_intra_threads(4)
        .map_err(text)?;
    if accelerate {
        builder = builder
            .with_execution_providers([ort::ep::NNAPI::default().build()])
            .map_err(text)?;
    }
    builder.commit_from_file(path).map_err(text)
}

fn infer(
    engine: &mut Engine,
    data: Vec<f32>,
    path: &str,
    size: usize,
    accelerate: bool,
) -> Result<Vec<f32>> {
    let key = format!("{path} {accelerate}");
    if engine.session.as_ref().map_or(true, |(k, _)| *k != key) {
        engine.session = None; // free the old model before loading another
        engine.session = Some((key, load(path, accelerate)?));
    }
    let (_, session) = engine.session.as_mut().ok_or_else(|| anyhow!("no model"))?;
    let input = Tensor::from_array(([1, 3, size, size], data)).map_err(text)?;
    let outputs = session.run(ort::inputs![input]).map_err(text)?;
    let (_, values) = outputs[0].try_extract_tensor::<f32>().map_err(text)?;
    Ok(values.to_vec())
}

/// Decodes a picture and turns it upright using its EXIF data.
fn decode(bytes: &[u8]) -> Result<RgbaImage> {
    let mut decoder = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()?
        .into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut picture = DynamicImage::from_decoder(decoder)?;
    picture.apply_orientation(orientation);
    Ok(picture.to_rgba8())
}

/// Picture -> normalized [1, 3, size, size] values.
fn prepare(picture: &RgbaImage, size: u32, imagenet_std: bool) -> Vec<f32> {
    let small = imageops::resize(picture, size, size, FilterType::Triangle);
    let top = small
        .pixels()
        .flat_map(|p| p.0[..3].iter().copied())
        .max()
        .unwrap_or(1)
        .max(1) as f32;
    let mean = [0.485, 0.456, 0.406];
    let std = if imagenet_std {
        [0.229, 0.224, 0.225]
    } else {
        [1.0, 1.0, 1.0]
    };
    let area = (size * size) as usize;
    let mut data = vec![0.0; 3 * area];
    for (i, pixel) in small.pixels().enumerate() {
        for c in 0..3 {
            data[c * area + i] = (pixel[c] as f32 / top - mean[c]) / std[c];
        }
    }
    data
}

/// Uses the model output as the transparency of the original picture.
fn apply_mask(picture: &mut RgbaImage, values: &[f32], size: u32) -> Result<()> {
    if values.len() < (size * size) as usize {
        return Err(anyhow!("unexpected model output"));
    }
    // BiRefNet returns raw scores, so squash them into 0..1 first
    let mut values = values[..(size * size) as usize].to_vec();
    if values.iter().any(|v| !(0.0..=1.0).contains(v)) {
        for v in &mut values {
            *v = 1.0 / (1.0 + (-*v).exp());
        }
    }
    let low = values.iter().copied().fold(f32::MAX, f32::min);
    let high = values.iter().copied().fold(f32::MIN, f32::max);
    let range = (high - low).max(1e-6);
    let small = GrayImage::from_fn(size, size, |x, y| {
        let v = values[(y * size + x) as usize];
        Luma([((v - low) / range * 255.0).round() as u8])
    });
    let (width, height) = picture.dimensions();
    let mask = imageops::resize(&small, width, height, FilterType::Triangle);
    for (pixel, m) in picture.pixels_mut().zip(mask.pixels()) {
        pixel[3] = (pixel[3] as u16 * m[0] as u16 / 255) as u8;
    }
    Ok(())
}

pub fn remove_background(
    image: Vec<u8>,
    model_path: String,
    size: u32,
    imagenet_std: bool,
    accelerate: bool,
) -> Result<CutOut> {
    let mut engine = ENGINE.lock().map_err(text)?;
    if !engine.started {
        // libonnxruntime.so comes from the Android package added in Gradle
        ort::init_from("libonnxruntime.so").map_err(text)?.commit();
        engine.started = true;
    }

    let mut picture = decode(&image)?;
    let data = prepare(&picture, size, imagenet_std);
    let side = size as usize;

    let mut used = if accelerate { "NNAPI + CPU" } else { "CPU" };
    let values = match infer(&mut engine, data.clone(), &model_path, side, accelerate) {
        Ok(values) => values,
        Err(_) if accelerate => {
            used = "CPU (accelerator failed)";
            infer(&mut engine, data, &model_path, side, false)?
        }
        Err(error) => return Err(error),
    };
    apply_mask(&mut picture, &values, size)?;

    let mut png = Cursor::new(Vec::new());
    picture.write_to(&mut png, image::ImageFormat::Png)?;
    Ok(CutOut {
        png: png.into_inner(),
        used: used.to_string(),
    })
}
