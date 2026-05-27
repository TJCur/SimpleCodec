#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>

#include "SimpleCodec.hpp"
#include "CodecIO.hpp"

namespace fs = std::filesystem;

int main(int argc, char **argv)
{
  // 1. Determine the Project Root
  fs::path root = fs::current_path();
  while (!fs::exists(root / "data") && root.has_parent_path()) //   // Keep going up until the "data" folder found
  {
    root = root.parent_path();
  }

  std::string inputFileName = "0558_1080.MP4";
  std::string outputFileName = "0558_com.myvid";

  std::string inputPath = (root / "data" / inputFileName).string();
  std::string outputPath = (root / "out" / outputFileName).string();

  std::cout << "inputPath: " << inputPath << std::endl;
  std::cout << "outputPath: " << outputPath << std::endl;

  std::cout << "Attempting to open: " << inputPath << std::endl;

  if (!fs::exists(inputPath))
  {
    std::cerr << "File does NOT exist at: " << fs::absolute(inputPath) << std::endl;
    return -1;
  }

  // uses windows native "Microsoft Media Foundation (MSMF) if users is on windows machine"
#ifdef _WIN32
  cv::VideoCapture cap(inputPath, cv::CAP_MSMF);
#else
  cv::VideoCapture cap(inputPath, cv::CAP_FFMPEG);
#endif

  if (!cap.isOpened())
  {
    std::cerr << "OpenCV stil was unable tp open file" << std::endl;
    return -1;
  }

  // encoding
  SimpleCodec codec;
  CodecIO codecIO;

  // 1. Get properties from the input video
  int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  int frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
  double fps = cap.get(cv::CAP_PROP_FPS);

  codecIO.openWrite(outputPath, frame_width, frame_height, (float)fps, codec.getBlockSize());

  EncodedResult currentResult;
  cv::Mat currentFrame;
  
  std::cout << "Encoding: " << inputFileName << " to: " << outputPath << std::endl;
  while (true)
  {
    cap >> currentFrame;
    if (currentFrame.empty())
    {
      break;
    }

    currentResult = codec.encode(currentFrame);
    codecIO.writeFrame(currentResult);
  }
  codecIO.close();
}
