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