# Compile
    mkdir build && cd build
    cmake ..
    cmake --build .

# Execution
## Encode and compress
    ./curCodec ../data/0558_720.MP4 ../out/0558_comp.myvid -bs=16 -qf=5 -sr=8
    ./curCodec input.mp4 output.myvid -bs=16 -qf=5 -sr=8

## Decode play and save as mp4 for convient viewing
    ./player ../out/0558_comp.myvid ../out/0558_comp.mp4
    ./player output.myvid output.mp4

command line interface:
"{help h usage ? |      | show this message }"
    "{@input                    |<none>| input video path }"
    "{@output                   |      | output myvid path }"
    "{blocksize bs              |16    | macroblock size (e.g. 8, 16, 32) }"
    "{quantization-factor qf    |5    | residual quantization factor (1-255) }"
    "{search-range sr           |8     | motion search range in pixels }";

# Demonstrate
    ./curCodec input.mp4 output.myvid -qf=256
    remove residual data by setting quantization factor to 256 (all data in range [-255,255] compress to 0)

    ./curCodec input.mp4 output.myvid -sr=0 - qf 40
    remove motion vectors by setting search range to 0. See impact of harsh quantization only.

File Format: 
Header: [4 bytes: Width] [4 bytes: Height] [4 Bytes fps] [4 Byte: BlockSize] [4 bytes: Frame Count]
Frames: (Initial frame stores I-Frame as its residual) (P-Frame): 

    [4 bytes: Number of Motion Vectors] 

    [List of dx, dy pairs]

    [Compressed Residual Pixels]