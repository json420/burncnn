#![recursion_limit = "256"]

mod data;
mod model;
mod training;

use crate::model::ModelConfig;
use burn::backend::Wgpu;

fn main() {
    println!("Hello, world!");

    type MyBackend = Wgpu<f32, i32>;

    let device = Default::default();
    let model = ModelConfig::new(10, 512).init::<MyBackend>(&device);
    println!("{model}");
}
