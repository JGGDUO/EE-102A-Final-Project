# EE-102A Final Project
Embedded system for image processing.

## Repository Layout
- `functions.py`: core math functions (edge detection to be added here)
- `<alt_fft_file>.py`: alternate implementation using a different FFT library; to be benchmarked on the Pi for reliability
- `test_bench_h.py`: early display code and pyserial port-reading
- `Hardware2.0/EE_102A_Final/Core/Src/main.c`: STM32 HAL code reading 3 analog channels

## Planned Control Structure
Two GPIO interrupt inputs will be added for buttons (joystick press and mode change).
Together with the 3-channel ADC input, this covers all required controls.

## Hardware Pinout (STM32)
| Pin | Function              | Type        |
|-----|-----------------------|-------------|
| PB0 | Joystick button       | GPIO input  |
| PB1 | Mode button           | GPIO input  |
| PC0 | Potentiometer         | ADC         |
| PC1 | Joystick X-axis       | ADC         |
| PC2 | Joystick Y-axis       | ADC         |

## Documentation
[Design notes (Google Doc)](https://docs.google.com/document/d/1_8HKitDf5WwtrLdQgE7cQMOT8tZZBE0NqPn9FXld3jM/edit?tab=t.0)

## Open Issues
- Raspberry Pi performance is untested; all testing so far has been on a development machine.
- Compare FFT library reliability and speed on the Pi.
- test_bench_h.py still needs some refinement
- Implement more math based functions