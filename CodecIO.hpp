#ifndef CODEC_IO
#define CODEC_IO

#include <fstream>
#include <string>
#include <vector>
#include <lz4.h>

#include "SimpleCodec.hpp"

/// @brief Handles binary file serialization/deserialization for the codec.
class CodecIO
{
public:
  CodecIO() = default;

  /**
   * @brief Cleans up the CodecIO object and ensures the file is properly finalized.
   */
  ~CodecIO() { close(); };

  /**
   * @brief Opens a file for binary writing and initializes the video header
   * with metadata needed for playback later.
   * * @param filename Path to the output file (e.g., "video.myvid").
   * @param width Image width in pixels.
   * @param height Image height in pixels.
   * @param fps Frames per second (stored as float).
   * @param blockSize The size of the macroblocks used in motion estimation.
   * @return true if file was created successfully, false otherwise.
   */
  bool openWrite(const std::string &filename, int width, int height, float fps, int blockSize);

  /**
   * @brief Serializes a single encoded frame to the disk.
   * * The frame is written in three parts:
   * 1. A 32-bit integer indicating the number of motion vectors.
   * 2. The raw binary data of the motion vector array.
   * 3. The raw pixel buffer of the 16-bit residual matrix.
   * * @param frame The EncodedResult structure containing vectors and residual.
   */
  void writeFrame(const EncodedResult &frame);

  /**
   * @brief Opens a custom codec file and parses the header metadata.
   * * @param filename Path to the .myvid file.
   * @return true if the header was read successfully and matches the expected format.
   */
  bool openRead(const std::string &filename);

  /**
   * @brief Reads the next frame from the binary stream.
   * * Dynamically allocates/resizes the EncodedResult to fit the data read from
   * the file.
   * * @param result Reference to an EncodedResult to be populated with file data.
   * @return true if a frame was successfully read, false if EOF or error.
   */
  bool readFrame(EncodedResult &frame);

  /** @brief Returns frame width of the file that is currently opened. */
  int getWidth() { return m_width; }

  /** @brief Returns frame height of the file that is currently opened. */
  int getHeight() { return m_height; }

  /** @brief Returns the total number of frames detected in the file header. */
  int getFrameCount() { return m_frameCount; }

  /** @brief Returns the intended playback speed (FPS). */
  float getFps() { return m_fps; }

  /** @brief Returns the macroblock size read from the file header. */
  int getBlockSize() { return m_blockSize; }

  /**
   * @brief Finalizes the file.
   * * Important: This seeks back to the header and overwrites the initial
   * frameCount placeholder with the actual number of frames processed.
   */
  void close();

private:
  std::fstream m_file;
  int m_width, m_height, m_blockSize, m_frameCountPos, m_frameCount;
  float m_fps;
};

#endif