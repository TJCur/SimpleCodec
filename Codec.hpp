#ifndef CODEC_HPP
#define CODEC_HPP

#include <opencv2/opencv.hpp>
#include <thread>
#include <vector>

struct MotionVector
{
  int dx = 0;
  int dy = 0;
};

struct EncodedResult
{
  cv::Mat residual;
  std::vector<MotionVector> motion_vectors;
};

/**
 * @brief A simple inter-frame compression logic handler.
 */
class SimpleCodec
{
public:
  SimpleCodec(
    int blocksize = 16, 
    int searchRange = 8,
    int residualQuantization = 5
  );
  ~SimpleCodec();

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
  MotionVector findBestMotionVector(const cv::Mat &currentBlock, const cv::Mat &reference, int centerX, int centerY);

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
  int getBlockSize() { return m_blockSize; };

  /** @brief Clears internal frame state. Call this before starting a new video. */
  void reset();

private:
  cv::Mat m_previousFrame; // stores previous frame for frame by frame calcualtaions
  int m_blockSize;
  int m_searchRange;
  int m_residualQuantization;
  int m_width;
  int m_height;

  cv::Mat m_yuvFrame;
  cv::Mat m_paddedFrame;

  // used in encodePframe
  cv::Mat m_reconBlock;
  cv::Mat m_reconstructedFrame;
  cv::Mat m_prevY;
  cv::Mat m_currentY;

  // used in decode
  cv::Mat m_bestMatch16;
  cv::Mat m_recon16;

  // used in findBestMotionVector
  cv::Mat m_refBlock;


  /**
   * @brief Prepares the input BGR frame for encoding by converting to YCrCb and padding.
   * @details Converts the input to the YCrCb color space and pads the dimensions 
   * to be a multiple of the codec's block size using border replication.
   * @param input Input BGR frame
   * @param output reference of cv::Mat where the result will be stored
   * @return true if preparation succeeded, false if frame is empty.
   */
  bool prepareFrameForEncoding(const cv::Mat &input, cv::Mat &output);

  /**
   * @brief Encodes the initial frame of a sequence as an I-Frame (Intra-coded).
   * @details Stores the frame as the reference for future P-Frames and converts 
   * the raw image data to a 16-bit signed residual format.
   * @param frame The prepared YCrCb frame.
   * @param result Output Mat containing the I-Frame data in CV_16S format.
   * @return true if encoding succeeded, false on memory or conversion error.
   */
  bool encodeIFrame(const cv::Mat &frame, cv::Mat &result);

  /**
   * @brief Encodes a subsequent frame using motion compensation (Inter-coded).
   * @details Performs block-matching against the reference frame, calculates 
   * motion vectors, and generates a quantized residual map.
   * @param frame The current prepared YCrCb frame.
   * @param result EncodedResult struct containing motion vectors and the residual map.
   * @return true if success, false if no reference frame exists or dimensions mismatch.
   */
  bool encodePFrame(const cv::Mat &frame, EncodedResult &result);

  /**
   * @brief Calculates the pixel-wise difference between two blocks.
   * @details Computes (currentBlock - bestMatchBlock) using 16-bit signed math 
   * to prevent underflow/overflow.
   * @param currentBlock The block from the current frame (CV_8U).
   * @param bestMatchBlock The block from the reference frame (CV_8U).
   * @param resultingResidual Output block containing the difference (CV_16S).
   * @return true if blocks match in size/channels and subtraction succeeds.
   */
  bool calculateResidual(const cv::Mat &currentBlock, const cv::Mat &bestMatchBlock, cv::Mat &resultingResidual);

  /**
   * @brief Applies quantization residual block using m_residualQuantization.
   * @details Performs lossy compression by dividing and then multiplying by 
   * m_residualQuantization. This simulates the information loss of the codec.
   * @param residualBlock The 16-bit residual data to be modified in-place.
   * @return true if quantization was applied, false if block is empty or quantization is 0.
   */
  bool quantizeResidual(cv::Mat &residualBlock);

  /**
   * @brief Reconstructs a block by combining a reference block and a residual.
   * @details Adds the residual back to the reference and uses saturate casting 
   * to clamp the final pixel values back to the [0, 255] range.
   * @param bestMatchBlock The reference block (CV_8U).
   * @param residualBlock The residual block (CV_16S).
   * @param result Output reconstructed block (CV_8U).
   * @param l_bestMatch16 scratchpad matrix used in multithreading
   * @param l_recon16  scratchpad matrix used in multiplthreading
   * @return true if inputs are valid and match in dimensions/channels.
   */
  bool reconstructBlock(const cv::Mat &bestMatchBlock, const cv::Mat &residualBlock, cv::Mat &result,  cv::Mat &l_bestMatch16, cv::Mat &l_recon16);
};

#endif // SIMPLE_CODEC_HPP