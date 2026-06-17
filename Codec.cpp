#include "Codec.hpp"

SimpleCodec::SimpleCodec(int blocksize, int searchRange, int residualQuantization)
    : m_blockSize(blocksize),
      m_searchRange(searchRange),
      m_residualQuantization(residualQuantization)
{
}

SimpleCodec::~SimpleCodec() {}

bool SimpleCodec::prepareFrameForEncoding(const cv::Mat &input, cv::Mat &output)
{
  if (input.empty())
  {
    std::cerr << "Error: Input frame is empty." << std::endl;
    return false;
  }

  try
  {
    // convert to YUV
    cv::cvtColor(input, m_yuvFrame, cv::COLOR_BGR2YCrCb);

    // padd out input to multiple of block size
    int padBottom = (m_blockSize - (m_yuvFrame.size().height % m_blockSize)) % m_blockSize;
    int padRight = (m_blockSize - (m_yuvFrame.size().width % m_blockSize)) % m_blockSize;
    cv::copyMakeBorder(m_yuvFrame, output, 0, padBottom, 0, padRight, cv::BORDER_REPLICATE);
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
    cv::extractChannel(m_previousFrame, m_prevY, 0); // 0 is the Y channel
    cv::extractChannel(frame, m_currentY, 0);

    if (result.residual.size() != frame.size() || result.residual.type() != CV_MAKETYPE(CV_16S, frame.channels()))
    {
      result.residual = cv::Mat::zeros(frame.size(), CV_MAKETYPE(CV_16S, frame.channels()));
      m_reconstructedFrame = cv::Mat::zeros(frame.size(), CV_MAKETYPE(CV_8U, frame.channels()));
    }
    else
    {
      result.residual.setTo(0);
      m_reconstructedFrame.setTo(0);
    }


    int blocksX = frame.cols / m_blockSize;
    int blocksY = frame.rows / m_blockSize;
    int totalBlocks = blocksX * blocksY;

    result.motion_vectors.clear();
    result.motion_vectors.resize(totalBlocks);

    unsigned int numThreads = std::thread::hardware_concurrency();
    if (numThreads == 0) numThreads = 2; // Fallback if system fails to detect cores

    // If we have fewer macroblock rows than threads, adjust thread count down
    if (static_cast<unsigned int>(blocksY) < numThreads) {
        numThreads = blocksY;
    }

    std::vector<std::thread> workers;
    workers.reserve(numThreads);

    auto workerTask = [&](int startRowBlock, int endRowBlock) {
      // Allocate thread-local scratchpads once per THREAD, not per block
      cv::Mat localRefBlock;
      cv::Mat localReconBlock;
      cv::Mat localBestMatch16, localRecon16; // Scratchpads for reconstruction

      cv::Mat currentBlock, currentYBlock;
    
      for (int blockYIdx = startRowBlock; blockYIdx < endRowBlock; blockYIdx++) {
        int y = blockYIdx * m_blockSize;

        for (int blockXIdx =0; blockXIdx < blocksX; blockXIdx++) {
          int x = blockXIdx * m_blockSize;
          int linearVectorIdx = blockYIdx * blocksX + blockXIdx;

          cv::Rect blockRect(x, y, m_blockSize, m_blockSize);

          currentBlock = frame(blockRect);
          currentYBlock = m_currentY(blockRect);

          MotionVector mv = findBestMotionVector(currentYBlock, m_prevY, x, y);
          result.motion_vectors[linearVectorIdx] = mv;

          // used motion vector to select best match block...
          cv::Rect refRect(x + mv.dx, y + mv.dy, m_blockSize, m_blockSize);
          cv::Mat bestMatchBlock = m_previousFrame(refRect);

          // calculate residual against best match block
          cv::Mat residualBlock = result.residual(blockRect);
          calculateResidual(currentBlock, bestMatchBlock, residualBlock);

          // stop drifting the m_previous frame has to be what the decode process will see to
          reconstructBlock(bestMatchBlock, residualBlock, localReconBlock, localBestMatch16, localRecon16);

          localReconBlock.copyTo(m_reconstructedFrame(blockRect));
        }
      }
    };

    // slice rows and spawn threads
    int rowsPerThread = blocksY / numThreads;
    int remainingRows = blocksY % numThreads;
    int currentStartRow = 0;

    for (unsigned int i=0; i< numThreads; i++) {
      int currentEndRow = currentStartRow + rowsPerThread;

      if (remainingRows > 0) {
        currentEndRow++;
        remainingRows--;
      }

      workers.push_back(std::thread(workerTask, currentStartRow, currentEndRow));
      currentStartRow = currentEndRow;
    }

    for (auto &t : workers) {
      if (t.joinable()) {
        t.join();
      }
    }

    m_reconstructedFrame.copyTo(m_previousFrame);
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

bool SimpleCodec::reconstructBlock(const cv::Mat &bestMatchBlock, const cv::Mat &residualBlock, cv::Mat &result, cv::Mat &l_bestMatch16, cv::Mat &l_recon16)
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
    bestMatchBlock.convertTo(l_bestMatch16, CV_16S); // Move to 16-bit for safe math
    cv::add(l_bestMatch16, residualBlock, l_recon16);
    l_recon16.convertTo(result, CV_8U); // Clamp back to 0-255 range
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

  if (!prepareFrameForEncoding(current, m_paddedFrame))
  {
    return result;
  }

  if (m_previousFrame.empty())
  {
    encodeIFrame(m_paddedFrame, result.residual);
  }
  else
  {
    encodePFrame(m_paddedFrame, result);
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

      MotionVector mv = result.motion_vectors[vectorIdx++];

      // find the reference block from the previous frame
      cv::Rect refRect(x + mv.dx, y + mv.dy, m_blockSize, m_blockSize);
      cv::Mat refBlock = m_previousFrame(refRect);

      cv::Mat residualBlock = result.residual(blockRect);

      cv::Mat reconBlock;
      reconstructBlock(refBlock, residualBlock, reconBlock, m_bestMatch16, m_recon16);

      // paste reconstructed block into final frame
      reconBlock.copyTo(decodedFrameYuv(blockRect));
    }
  }

  // update previous frame for next round
  decodedFrameYuv.copyTo(m_previousFrame);

  // crop out padding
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

void SimpleCodec::reset()
{
  m_previousFrame.release();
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