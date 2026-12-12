# KC Precision Arm

A 3D-printed robotic arm designed to mirror human hand and arm movements through real-time computer vision.

## Overview

KC Precision Arm is an interdisciplinary engineering project combining computer vision, embedded systems, circuit design, and mechanical engineering.

The system uses a webcam to track hand movements and translates the captured movement into commands for a physical robotic arm.

## Technologies

- Python
- OpenCV
- MediaPipe
- Arduino Uno
- PCA9685 PWM Driver
- SolidWorks / CAD

## System Architecture

1. **Computer Vision:** MediaPipe and OpenCV process webcam input to identify hand movements.
2. **Movement Processing:** Python processes tracking information into control commands.
3. **Embedded Control:** Arduino receives commands and controls the connected servos.
4. **Mechanical System:** The robotic arm reproduces the corresponding movements.

## Hardware

- Arduino Uno
- PCA9685 PWM Driver
- Servo Motors
- Custom circuit incorporating a buck converter
- 3D-printed mechanical components

## Repository Structure

- `cad/` - Mechanical designs and CAD files.
- `code/` - Computer vision and embedded programming.
- `images/` - Project images.

## Demonstration

[![KC Precision Arm Demonstration](https://img.youtube.com/vi/olwDLI7SHLY/0.jpg)](https://youtube.com/shorts/olwDLI7SHLY)

## Project Photos

![KC Precision Arm - Image 1](images/IMG_5426.JPG)

![KC Precision Arm - Image 2](images/IMG_5427.JPG)

## Development

This project was developed as a freshman-year engineering project at New York University.
