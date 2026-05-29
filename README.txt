in build folder:
cmake ..
cmake --build .
./MyCodec

then
./player




File Format: 
Header: [4 bytes: Width] [4 bytes: Height] [4 Bytes fps] [4 Byte: BlockSize] [4 bytes: Frame Count]
Frames: (Initial frame stores I-Frame as its residual) (P-Frame): 

    [4 bytes: Number of Motion Vectors] 

    [List of dx, dy pairs]

    [Compressed Residual Pixels]


    720 * 1280 video encoded to 1,684,167,632 bytes = (720*1280*2(16bit residual) * 3(color channels) + 4(vector count)) * 303( frames) + 302 (frames first has no vectors) * 80 * 45 (num macro blocks) * 8 (size of motion vector)
    applying lz4 compression reduced size to 248,338,870 bytes