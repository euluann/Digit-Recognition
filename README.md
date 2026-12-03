# Digit Recognition
A lightweight local neural network for digit recognition written in C and trained with backward, using my own neural network library.

## Features
- Digit recognition tester
- Easy and straightforward training
- Configurable network architecture
- Configurable training
- Data augmentation
- Training data generator
- Training data analyzer
- 17200 Training data
- Written in pure C
- Easy and straightforward build

## Build
```bash
make
```

## Executable Usage
### `main`:
For neural network testing and training data generation.
### `train`:
For neural network training using backward (before training, extract training_data.zip into data/training_data/).
### `data_augmentation`:
For duplicate training data applying translation.
### `saves_verify`:
For training data analysis.

## Building
Requires GCC or another compatible C compiler

## Neuronlib
See the [Neuronlib Repository](https://github.com/euluann/neuronlib/), library used in this project

## License
MIT License
