# EE-102A-Final-Project
Embedded System for Image Processing

`functions.py` - contains all the math functions (add edge detection here)\
`test_bench_h.py` - contains an early version of the display code and pyserial for reading port inputs\
`\Hardware2.0\EE_102A_Final\Core\Src\main.c` - contains the HAL code the STM32 to read in on three 3 analog channels, and 2 buttons.

The current planned structure is to add two additional GPIO interrupt inputs for two buttons (one on joystick and one to change mode)\
This combined with the three chanel ADC input will be enough to implement all the controls that we need.

Some documentation that I (Gemini) made:\
https://docs.google.com/document/d/1_8HKitDf5WwtrLdQgE7cQMOT8tZZBE0NqPn9FXld3jM/edit?tab=t.0

Current Concerns and Notes:
- Raspberry Pi Optimization, all of the tests have been done on my hardware.
- There also exist another file in functions that uses a different fft library, will be tested on the PI and we can measure reliability.