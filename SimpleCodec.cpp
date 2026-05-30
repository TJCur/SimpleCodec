#include "SimpleCodec.hpp"

SimpleCodec::SimpleCodec(int threshold, int blocksize, int searchRange, int residualQuantization)
    : m_threshold(threshold),
      m_blockSize(blocksize),
      m_searchRange(searchRange),
      m_residualQuantization(residualQuantization)
{
}

SimpleCodec::~SimpleCodec() {}

bool SimpleCodec::prepareFrameForEncoding(cv::Mat &frame)
{
  if (frame.empty())
  {
    std::cerr << "Error: Input frame is empty." << std::endl;
    return false;
  }

  try
  {
    // convert to YUV
    cv::cvtColor(frame, frame, cv::COLOR_BGR2YCrCb);

    // padd out input to multiple of block size
    int padBottom = (m_blockSize - (frame.size().height % m_blockSize)) % m_blockSize;
    int padRight = (m_blockSize - (frame.size().width % m_blockSize)) % m_blockSize;
    cv::copyMakeBorder(frame, frame, 0, padBottom, 0, padRight, cv::BORDER_REPLICATE);
  }
  catch (const cv::Exception &e)
  {
    std::cerr << "OpenCV Exception in encodePFrame: " << e.what() << std::endl;
    return false;
  }

  return true;
}

bool SimpleCodec::encodeIFrame(const cv::Mat &frame, cv::Mat &result)
{
  if (frame.empty())
  {
    return false;
  }

  try
  {
    frame.copyTo(m_previousFrame);
    frame.convertTo(result, CV_MAKETYPE(CV_16S, frame.channels()));
    return true;
  }
  catch (const cv::Exception &e)
  {
    std::cerr << "OpenCV Error in encodeIFrame: " << e.what() << std::endl;
    return false;
  }
}

bool SimpleCodec::encodePFrame(const cv::Mat &frame, EncodedResult &result)
{
  if (frame.empty())
  {
    std::cerr << "Error: Input frame is empty." << std::endl;
    return false;
  }

  if (m_previousFrame.empty() || frame.size() != m_previousFrame.size())
  {
    std::cerr << "Error: Reference frame missing or size mismatch." << std::endl;
    return false;
  }

  try
  {

    // extract Y channel of previous frame
    std::vector<cv::Mat> prevChannels;
    cv::split(m_previousFrame, prevChannels);
    cv::Mat &prevY = prevChannels[0];

    std::vector<cv::Mat> channels;
    cv::split(frame, channels);
    cv::Mat &currentY = channels[0];

    // loop over macro blocks
    result.residual = cv::Mat::zeros(frame.size(), CV_MAKETYPE(CV_16S, frame.channels()));
    result.vectors.clear();
    cv::Mat renconstructedFrame = cv::Mat::zeros(frame.size(), CV_MAKETYPE(CV_8U, frame.channels()));

    for (int y = 0; y <= frame.rows - m_blockSize; y += m_blockSize)
    {
      for (int x = 0; x <= frame.cols - m_blockSize; x += m_blockSize)
      {
        cv::Rect blockRect(x, y, m_blockSize, m_blockSize);

        if ((blockRect & cv::Rect(0, 0, frame.cols, frame.rows)) != blockRect)
          continue;

        cv::Mat currentBlock = frame(blockRect);
        cv::Mat currentYBlock = currentY(blockRect);

        MotionVector mv = findBestMotionVector(currentYBlock, prevY, x, y);
        result.vectors.push_back(mv);

        // used motion vector to select best match block...
        cv::Rect refRect(x + mv.dx, y + mv.dy, m_blockSize, m_blockSize);
        cv::Mat bestMatchBlock = m_previousFrame(refRect);

        // calculate residual against best match block
        cv::Mat residualBlock = result.residual(blockRect);
        calculateResidual(currentBlock, bestMatchBlock, residualBlock);

        // stop drifting the m_previous frame has to be what the decode process will see to
        cv::Mat reconBlock;
        reconstructBlock(bestMatchBlock, residualBlock, reconBlock);

        reconBlock.copyTo(renconstructedFrame(blockRect)); // Update the reference
      }
    }

    renconstructedFrame.copyTo(m_previousFrame);
    return true;
  }
  catch (const cv::Exception &e)
  {
    std::cerr << "OpenCV Exception in encodePFrame: " << e.what() << std::endl;
    return false;
  }
  catch (const std::exception &e)
  {
    std::cerr << "Standard Exception in encodePFrame: " << e.what() << std::endl;
    return false;
  }
}

bool SimpleCodec::calculateResidual(const cv::Mat &currentBlock, const cv::Mat &bestMatchBlock, cv::Mat &resultingResidual)
{
  if (currentBlock.empty() || bestMatchBlock.empty())
  {
    std::cerr << "Error: One or more input blocks are empty." << std::endl;
    return false;
  }

  if (currentBlock.size() != bestMatchBlock.size() ||
      currentBlock.channels() != bestMatchBlock.channels())
  {
    std::cerr << "Error: Block dimension or channel mismatch." << std::endl;
    return false;
  }

  try
  {
    cv::subtract(currentBlock, bestMatchBlock, resultingResidual, cv::noArray(), CV_16S);

    quantizeResidual(resultingResidual);

    return true;
  }
  catch (const cv::Exception &e)
  {
    std::cerr << "OpenCV Exception in calculateResidual: " << e.what() << std::endl;
    return false;
  }
}

bool SimpleCodec::quantizeResidual(cv::Mat &residualBlock)
{
  if (residualBlock.empty() || m_residualQuantization <= 0)
  {
    std::cerr << "Error: residualBlock is empty or quantization factor is invalid." << std::endl;
  }

  if (m_residualQuantization <= 1)
    return true;

  try
  {
    if (m_residualQuantization > 0)
    {
      cv::Mat pos = (residualBlock >= 0);
      cv::Mat neg = (residualBlock < 0);
      cv::Mat signBit;
      cv::subtract(pos, neg, signBit, cv::noArray(), CV_16S);
      signBit.convertTo(signBit, CV_16S, 1.0 / 255.0);

      // Apply 'Nudge' toward zero
      int halfQ = m_residualQuantization / 2;
      residualBlock -= halfQ * signBit;

      cv::divide(residualBlock, m_residualQuantization, residualBlock);
      residualBlock *= m_residualQuantization;
      
    }
    return true;
  }
  catch (const std::exception &e)
  {
    std::cerr << "Standard Exception in quantizeResidual: " << e.what() << std::endl;
    return false;
  }
}

bool SimpleCodec::reconstructBlock(const cv::Mat &bestMatchBlock, const cv::Mat &residualBlock, cv::Mat &result)
{
  if (bestMatchBlock.empty() || residualBlock.empty())
  {
    std::cerr << "Error: One or more input blocks are empty." << std::endl;
    return false;
  }

  if (bestMatchBlock.size() != residualBlock.size() ||
      bestMatchBlock.channels() != residualBlock.channels())
  {
    std::cerr << "Error: Block dimension or channel mismatch." << std::endl;
    return false;
  }

  try
  {
    cv::Mat bestMatch16, recon16;
    bestMatchBlock.convertTo(bestMatch16, CV_16S); // Move to 16-bit for safe math
    cv::add(bestMatch16, residualBlock, recon16);
    recon16.convertTo(result, CV_8U); // Clamp back to 0-255 range
    return true;
  }
  catch (const cv::Exception &e)
  {
    std::cerr << "OpenCV Exception in reconstructBlock: " << e.what() << std::endl;
    return false;
  }
}

EncodedResult SimpleCodec::encode(const cv::Mat &current)
{
  EncodedResult result;
  cv::Mat workingFrame;
  workingFrame = current.clone();

  prepareFrameForEncoding(workingFrame);

  if (m_previousFrame.empty())
  {
    // std::cout << "first frame type and channels and size: " << workingFrame.type() << " " << workingFrame.channels() << " " << workingFrame.size() << std::endl;
    encodeIFrame(workingFrame, result.residual);
  }
  else
  {
    encodePFrame(workingFrame, result);
  }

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

      cv::Mat residualBlock = result.residual(blockRect);

      cv::Mat reconBlock;
      reconstructBlock(refBlock, residualBlock, reconBlock);
      // paste reconstructed block into final frame
      reconBlock.copyTo(decodedFrameYuv(blockRect));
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

MotionVector SimpleCodec::findBestMotionVector(const cv::Mat &currentBlock, const cv::Mat &reference, int centerX, int centerY)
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