#include "CodecIO.hpp"


bool CodecIO::openWrite(const std::string &filename, int width, int height, float fps, int blockSize)
{
  m_file.open(filename, std::ios::out | std::ios::binary);
  if (!m_file.is_open())
    return false;

  m_width = width;
  m_height = height;
  m_fps = fps;
  m_blockSize = blockSize;

  m_frameCount = 0;

  // Write a simple header
  m_file.write(reinterpret_cast<char *>(&width), sizeof(width));
  m_file.write(reinterpret_cast<char *>(&height), sizeof(height));
  m_file.write(reinterpret_cast<char *>(&fps), sizeof(fps));
  m_file.write(reinterpret_cast<char *>(&blockSize), sizeof(blockSize));
  m_frameCountPos = m_file.tellp();
  m_file.write(reinterpret_cast<char *>(&m_frameCount), sizeof(m_frameCount)); // handle frame count after??
  return true;
}

void CodecIO::writeFrame(const EncodedResult &frame)
{

  // 1. Write the number of motion vectors
  uint32_t vectorCount = static_cast<uint32_t>(frame.vectors.size());
  m_file.write(reinterpret_cast<char *>(&vectorCount), sizeof(vectorCount));
  m_frameCount++;

  // 2. Write the motion vectors themselves
  if (vectorCount > 0)
  {
    m_file.write(reinterpret_cast<const char *>(frame.vectors.data()),
                 vectorCount * sizeof(MotionVector));
  }

  size_t rawSize = frame.residual.total() * frame.residual.elemSize();

  std::vector<char> compressedBuffer(LZ4_compressBound(rawSize));
  int compressedSize = LZ4_compress_default(
      reinterpret_cast<const char *>(frame.residual.data),
      compressedBuffer.data(),
      rawSize,
      compressedBuffer.size()
  );

  // 3. Write the COMPRESSED size first, then the data
  m_file.write(reinterpret_cast<char*>(&compressedSize), sizeof(compressedSize));
  m_file.write(compressedBuffer.data(), compressedSize);
}

bool CodecIO::openRead(const std::string &filename)
{
  // Open with 'in' for reading and 'binary'
  m_file.open(filename, std::ios::in | std::ios::binary);

  if (!m_file.is_open())
    return false;

  // Read the header in the EXACT same order as it was written
  m_file.read(reinterpret_cast<char *>(&m_width), sizeof(m_width));
  m_file.read(reinterpret_cast<char *>(&m_height), sizeof(m_height));
  m_file.read(reinterpret_cast<char *>(&m_fps), sizeof(m_fps));
  m_file.read(reinterpret_cast<char *>(&m_blockSize), sizeof(m_blockSize));
  m_file.read(reinterpret_cast<char *>(&m_frameCount), sizeof(m_frameCount));

  return m_file.good(); // Returns true if header was successfully read
}

bool CodecIO::readFrame(EncodedResult &result)
{
  uint32_t numVectors = 0;
  if (!m_file.read(reinterpret_cast<char *>(&numVectors), sizeof(numVectors)))
    return false;

  // 1. Read Vectors
  result.vectors.resize(numVectors);
  if (numVectors > 0)
  {
    m_file.read(reinterpret_cast<char *>(result.vectors.data()),
                numVectors * sizeof(MotionVector));
  }

  // 2. Prepare and Read Residual
  int compressedSize = 0 ;
  if (!m_file.read(reinterpret_cast<char *>(&compressedSize), sizeof(compressedSize)))
    return false;
  
  std::vector<char> compressedBuffer(compressedSize);
  m_file.read(compressedBuffer.data(), compressedSize);

  // padd out input to multiple of block size
  int padBottom = (m_blockSize - (m_height % m_blockSize)) % m_blockSize;
  int padRight = (m_blockSize - (m_width % m_blockSize)) % m_blockSize;
  
  result.residual = cv::Mat(m_height+padBottom, m_width+padRight, CV_MAKETYPE(CV_16S, 3));
  size_t rawSize = result.residual.total() * result.residual.elemSize();
  
  int decompressBytes = LZ4_decompress_safe(
    compressedBuffer.data(),
    reinterpret_cast<char*>(result.residual.data),
    compressedSize,
    static_cast<int>(rawSize)
  );

  if (decompressBytes < 0) // error decompression failed
  { 
    return false;
  }

  return true;
}

int CodecIO::getWidth() { return m_width; }

int CodecIO::getHeight() { return m_height; }

int CodecIO::getFrameCount() { return m_frameCount; }

float CodecIO::getFps() { return m_fps; };

int CodecIO::getBlockSize() { return m_blockSize; };

void CodecIO::close()
{
  if (m_file.is_open()) {
    m_file.seekp(m_frameCountPos, std::ios::beg);
    m_file.write(reinterpret_cast<char*>(&m_frameCount), sizeof(m_frameCount));

    m_file.close();
  }
}