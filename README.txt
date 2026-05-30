in build folder:
cmake ..
cmake --build .

encode and compress
./curCodec ../data/0558_720.MP4 ../out/0558_comp.myvid

decode play and save as mp4 for convient viewing
./player ../out/0558_comp.myvid ../out/0558_comp.mp4

command line interface:
"{help h usage ? |      | show this message }"
    "{@input         |<none>| input video path }"
    "{@output        |      | output myvid path }"
    "{blocksize bs    |16    | macroblock size (e.g. 8, 16, 32) }"
    "{quant qf        |10    | residual quantization factor (1-255) }"
    "{range sr        |8     | motion search range in pixels }";


File Format: 
Header: [4 bytes: Width] [4 bytes: Height] [4 Bytes fps] [4 Byte: BlockSize] [4 bytes: Frame Count]
Frames: (Initial frame stores I-Frame as its residual) (P-Frame): 

    [4 bytes: Number of Motion Vectors] 

    [List of dx, dy pairs]

    [Compressed Residual Pixels]


    1.6Gb   720 * 1280 video encoded to 1,684,167,632 bytes = (720*1280*2(16bit residual) * 3(color channels) + 4(vector count)) * 303( frames) + 302 (frames first has no vectors) * 80 * 45 (num macro blocks) * 8 (size of motion vector)
    256Mb   applying lz4 compression reduced size to 248,338,870 bytes
    85Mb    adding quantization with q factor 0f 5 file size