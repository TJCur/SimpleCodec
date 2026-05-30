#ifndef SIMPLE_CODEC_HPP
#define SIMPLE_CODEC_HPP

#include <opencv2/opencv.hpp>

struct MotionVector
{
  int dx = 0;
  int dy = 0;
};

struct EncodedResult
{
  cv::Mat residual;
  std::vector<MotionVector> vectors;
};

/**
 * @brief A simple inter-frame compression logic handler.
 */
class SimpleCodec
{
public:
  SimpleCodec(
    int threshold = 5, 
    int blocksize = 16, 
    int searchRange = 4,
    int residualQuantization = 50
  ); // Constructor
  ~SimpleCodec();                                                          // Destructor

  SimpleCodec& setThreshold(int t) { m_threshold = t; return *this; }
  SimpleCodec& setBlockSize(int b) { m_blockSize = b; return *this; }
  SimpleCodec& setSearchRange(int r) { m_searchRange = r; return *this; }
  SimpleCodec& setResidualQuantization(int q) { m_residualQuantization = q; return *this; }
  SimpleCodec& setWidth(int w) { m_width = w; return *this; }
  SimpleCodec& setHeight(int h) { m_height = h; return *this; }


  /**
   * @brief Encodes a single frame by calculating motion vectors and residuals.
   * * If it's the first frame, it is treated as an I-Frame (the full image is stored
   * as the residual). Subsequent frames are P-Frames, where only the difference
   * from the previous frame is stored.
   * * @param current The 8-bit input frame from the video source.
   * @return EncodedResult Structure containing motion vectors and 16-bit signed residual map.
   */
  EncodedResult encode(const cv::Mat &current);

  /**
   * @brief Performs a Full Search within the searchRange to find the best match block.
   * * Uses SAD (Sum of Absolute Differences) to determine the best match.
   * * @param currentBlock The macroblock from the current frame.
   * @param reference The previous frame used for searching.
   * @param centerX The x-coordinate of the block in the current frame.
   * @param centerY The y-coordinate of the block in the current frame.
   * @return MotionVector The dx and dy offsets that minimize SAD.
   */
  MotionVector findBestMV(const cv::Mat &currentBlock, const cv::Mat &reference, int centerX, int centerY);

  /**
   * @brief Reconstructs an 8-bit frame from a residual map and motion vectors.
   * * @param result The EncodedResult containing the residual and motion data.
   * @return cv::Mat The reconstructed 8-bit image for display.
   */
  cv::Mat decode(const EncodedResult &residual);

  /**
   * @brief Scales and offsets a 16-bit residual for human visualization.
   * * Maps 0 (no difference) to 128 (grey), negative diffs to darker, positive to lighter.
   * * @param residual The raw 16-bit residual matrix.
   * @return cv::Mat An 8-bit visual representation.
   */
  cv::Mat getVisualResidual(const cv::Mat &residual);

  /** @brief Returns the current macroblock size. */
  int getBlockSize();

  /** @brief Clears internal frame state. Call this before starting a new video. */
  void reset();

private:
  cv::Mat m_previousFrame; // stores previous frame for frame by frame calcualtaions
  int m_threshold;
  int m_blockSize;
  int m_searchRange;
  int m_residualQuantization;
  int m_width;
  int m_height;
};

#endif // SIMPLE_CODEC_HPP