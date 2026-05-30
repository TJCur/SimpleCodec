#include "SimpleCodec.hpp"

SimpleCodec::SimpleCodec(int threshold, int blocksize, int searchRange, int residualQuantization)
    : m_threshold(threshold),
      m_blockSize(blocksize),
      m_searchRange(searchRange),
      m_residualQuantization(residualQuantization)
{
}

SimpleCodec::~SimpleCodec() {}

EncodedResult SimpleCodec::encode(const cv::Mat &current)
{
  EncodedResult result;

  // convert to YUV
  cv::Mat currentYuv;
  cv::cvtColor(current, currentYuv, cv::COLOR_BGR2YCrCb);

  std::vector<cv::Mat> channels;
  cv::split(currentYuv, channels);

  cv::Mat& currentY = channels[0];

  if (m_previousFrame.empty())
  {
    // first residual is effectively the I-frame.
    currentYuv.copyTo(m_previousFrame); // for first frame just save the frame and move on

    std::cout << "first frame type and size: " << current.type() << " " << current.channels() << " " << current.size() << std::endl;

    currentYuv.convertTo(result.residual, CV_MAKETYPE(CV_16S, current.channels()));
    return result;
  }

  // extract Y channel of previous frame
  std::vector<cv::Mat> prevChannels;
  cv::split(m_previousFrame, prevChannels);

  cv::Mat& prevY = prevChannels[0];

  // loop over macro blocks
  result.residual = cv::Mat::zeros(currentYuv.size(), CV_MAKETYPE(CV_16S, current.channels()));
  result.vectors.clear();

  for (int y = 0; y <= currentYuv.rows - m_blockSize; y += m_blockSize)
  {
    for (int x = 0; x <= currentYuv.cols - m_blockSize; x += m_blockSize)
    {
      cv::Rect blockRect(x, y, m_blockSize, m_blockSize);
      cv::Mat currentBlock = currentYuv(blockRect);
      cv::Mat currentYBlock = currentY(blockRect);

      MotionVector mv = findBestMV(currentYBlock, prevY, x, y);
      result.vectors.push_back(mv);

      // used motion vector to select best match block...
      cv::Rect refRect(x + mv.dx, y + mv.dy, m_blockSize, m_blockSize);
      cv::Mat bestMatchBlock = m_previousFrame(refRect);

      // calculate residual against best match block
      cv::Mat residualBlock;
      cv::subtract(currentBlock, bestMatchBlock, residualBlock, cv::noArray(), CV_16S);

      // quantization residual block for better compression
      // 1. Divide and truncate (This forces values between -255 and 255 to become 0, Qf, or -Qf)
      residualBlock.convertTo(residualBlock, CV_16S, 1.0 / m_residualQuantization);

      // 2. Multiply back to original scale
      residualBlock *= m_residualQuantization;

      // paste residual into the full residual map
      residualBlock.copyTo(result.residual(blockRect));
    }
  }
  currentYuv.copyTo(m_previousFrame);
  return result;
}

cv::Mat SimpleCodec::decode(const EncodedResult &result)
{
  if (m_previousFrame.empty())
  {
    // first frame is I-Frame
    result.residual.convertTo(m_previousFrame, CV_8U);

    cv::Mat outputBGR;
    cv::cvtColor(m_previousFrame, outputBGR, cv::COLOR_YCrCb2BGR);
    return outputBGR;
  }

  cv::Mat decodedFrameYuv = cv::Mat::zeros(result.residual.size(), CV_MAKETYPE(CV_8U, result.residual.channels()));
  int vectorIdx = 0;

  // for each macro block
  for (int y = 0; y <= decodedFrameYuv.rows - m_blockSize; y += m_blockSize)
  {
    for (int x = 0; x <= decodedFrameYuv.cols - m_blockSize; x += m_blockSize)
    {
      cv::Rect blockRect(x, y, m_blockSize, m_blockSize);

      MotionVector mv = result.vectors[vectorIdx++];

      // find the reference blcok from the previous frame
      cv::Rect refRect(x + mv.dx, y + mv.dy, m_blockSize, m_blockSize);
      cv::Mat refBlock = m_previousFrame(refRect);

      // extract residual block from residual map
      cv::Mat residualBlock = result.residual(blockRect);

      cv::Mat reconBlock;
      cv::add(refBlock, residualBlock, reconBlock, cv::noArray(), CV_8U);

      // paste reconstructed block into final frame
      reconBlock.copyTo(decodedFrameYuv(blockRect));
    }
  }

  // update previous frame for next round
  decodedFrameYuv.copyTo(m_previousFrame);

  cv::Mat outputBGR;
  cv::cvtColor(decodedFrameYuv, outputBGR, cv::COLOR_YCrCb2BGR);

  return outputBGR;
}

cv::Mat SimpleCodec::getVisualResidual(const cv::Mat &residual)
{
  cv::Mat visual;
  residual.convertTo(visual, CV_8U, 1.0, 128.0);
  return visual;
}

int SimpleCodec::getBlockSize() { return m_blockSize; }

void SimpleCodec::reset()
{
  m_previousFrame.release(); // Clears the memory
}

MotionVector SimpleCodec::findBestMV(const cv::Mat &currentBlock, const cv::Mat &reference, int centerX, int centerY)
{
  MotionVector bestMV = {0, 0};
  double minSAD = std::numeric_limits<double>::max();

  for (int dy = -m_searchRange; dy <= m_searchRange; dy++)
  {
    for (int dx = -m_searchRange; dx <= m_searchRange; dx++)
    {

      int refX = centerX + dx;
      int refY = centerY + dy;

      // cap at image boundaries!
      if (refX < 0 || refY < 0 ||
          refX + m_blockSize > reference.cols ||
          refY + m_blockSize > reference.rows)
      {
        continue;
      }

      // make a cv:Mat of the refr
      cv::Rect refRect(refX, refY, m_blockSize, m_blockSize);
      cv::Mat refBlock = reference(refRect);

      // 2. Calculate SAD (Sum of Absolute Differences)
      // norm(A, B, NORM_L1) is equivalent to sum(abs(A - B))
      double sad = cv::norm(currentBlock, refBlock, cv::NORM_L1);

      if (sad < minSAD)
      {
        minSAD = sad;
        bestMV.dx = dx;
        bestMV.dy = dy;
      }
    }
  }
  return bestMV;
}