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
  cv::Mat workingFrame;

  // convert to YUV
  cv::cvtColor(current, workingFrame, cv::COLOR_BGR2YCrCb);

  // padd out input to multiple of block size
  int padBottom = (m_blockSize - (workingFrame.size().height % m_blockSize)) % m_blockSize;
  int padRight = (m_blockSize - (workingFrame.size().width % m_blockSize)) % m_blockSize;

  // padd out to make multiple of block size
  cv::copyMakeBorder(workingFrame, workingFrame, 0, padBottom, 0, padRight, cv::BORDER_REPLICATE);

  std::vector<cv::Mat> channels;
  cv::split(workingFrame, channels);

  cv::Mat &currentY = channels[0];

  if (m_previousFrame.empty())
  {
    // first residual is effectively the I-frame.
    workingFrame.copyTo(m_previousFrame); // for first frame just save the frame and move on

    std::cout << "first frame type and channels and size: " << workingFrame.type() << " " << workingFrame.channels() << " " << workingFrame.size() << std::endl;

    workingFrame.convertTo(result.residual, CV_MAKETYPE(CV_16S, workingFrame.channels()));
    return result;
  }

  // extract Y channel of previous frame
  std::vector<cv::Mat> prevChannels;
  cv::split(m_previousFrame, prevChannels);
  cv::Mat &prevY = prevChannels[0];

  // loop over macro blocks
  result.residual = cv::Mat::zeros(workingFrame.size(), CV_MAKETYPE(CV_16S, workingFrame.channels()));
  result.vectors.clear();

  cv::Mat renconstructedFrame = cv::Mat::zeros(workingFrame.size(), CV_MAKETYPE(CV_8U, workingFrame.channels()));

  for (int y = 0; y <= workingFrame.rows - m_blockSize; y += m_blockSize)
  {
    for (int x = 0; x <= workingFrame.cols - m_blockSize; x += m_blockSize)
    {
      cv::Rect blockRect(x, y, m_blockSize, m_blockSize);
      cv::Mat currentBlock = workingFrame(blockRect);

      cv::Mat currentYBlock = currentY(blockRect);

      MotionVector mv = findBestMV(currentYBlock, prevY, x, y);
      result.vectors.push_back(mv);

      // used motion vector to select best match block...
      cv::Rect refRect(x + mv.dx, y + mv.dy, m_blockSize, m_blockSize);
      cv::Mat bestMatchBlock = m_previousFrame(refRect);

      // calculate residual against best match block
      cv::Mat residualBlock;
      cv::subtract(currentBlock, bestMatchBlock, residualBlock, cv::noArray(), CV_16S);

      // After multiplying back by m_residualQuantization
      // Clamp the residual to [-255, 255]
      cv::threshold(residualBlock, residualBlock, 255, 255, cv::THRESH_TRUNC);
      cv::threshold(residualBlock, residualBlock, -255, -255, cv::THRESH_TOZERO_INV);

      residualBlock /= m_residualQuantization;
      residualBlock *= m_residualQuantization;

      residualBlock.copyTo(result.residual(blockRect));

      // stop drifting the m_previous frame has to be what the decode process will see to
      // cv::Mat reconBlock;
      cv::Mat bestMatch16, recon16, recon8;
      bestMatchBlock.convertTo(bestMatch16, CV_16S); // Move to 16-bit for safe math
      cv::add(bestMatch16, residualBlock, recon16);
      recon16.convertTo(recon8, CV_8U);       // Clamp back to 0-255 range
      recon8.copyTo(renconstructedFrame(blockRect)); // Update the reference
    }
  }
  // working frame has been rewrittin with the results of the best match from the motion vector plus the residuals quantized
  renconstructedFrame.copyTo(m_previousFrame);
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

      cv::Mat refBlock16;
      refBlock.convertTo(refBlock16, CV_16S);

      // extract residual block from residual map
      cv::Mat residualBlock = result.residual(blockRect);

      cv::Mat reconBlock16;
      cv::add(refBlock16, residualBlock, reconBlock16, cv::noArray(), CV_16S);

      cv::Mat reconBlock8;
      reconBlock16.convertTo(reconBlock8, CV_8U);

      // paste reconstructed block into final frame
      reconBlock8.copyTo(decodedFrameYuv(blockRect));
    }
  }

  // update previous frame for next round
  decodedFrameYuv.copyTo(m_previousFrame);

  // cropp down to acutal size
  // padd out input to multiple of block size

  cv::Mat croppedFrame = decodedFrameYuv(cv::Rect(0, 0, m_width, m_height));

  cv::Mat outputBGR;
  cv::cvtColor(croppedFrame, outputBGR, cv::COLOR_YCrCb2BGR);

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

      // Calculate SAD (Sum of Absolute Differences)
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