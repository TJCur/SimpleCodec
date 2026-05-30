#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>

#include "SimpleCodec.hpp"
#include "CodecIO.hpp"

namespace fs = std::filesystem;

void printUsage(const char *exeName)
{
  std::cout << "Usage: " << exeName << " <input_path> [output_path]\n"
            << "Example: " << exeName << " video.mp4 compressed.myvid\n";
}

int main(int argc, char **argv)
{
  // 1. Basic Argument Validation
  if (argc < 2)
  {
    printUsage(argv[0]);
    return -1;
  }

  std::string inputPath = argv[1];
  std::string outputPath;

  // 2. Determine Output Path
  if (argc >= 3)
  {
    outputPath = argv[2];
  }
  else
  {
    // Default: use input filename with .myvid extension in current directory
    fs::path p(inputPath);
    outputPath = p.stem().string() + "_comp.myvid";
  }

  // 3. File Verification
  if (!fs::exists(inputPath))
  {
    std::cerr << "Error: Input file does not exist: " << inputPath << std::endl;
    return -1;
  }

  std::cout << "Input:  " << inputPath << std::endl;
  std::cout << "Output: " << outputPath << std::endl;

  // -- processing logic
  // uses windows native "Microsoft Media Foundation (MSMF) if users is on windows machine"
#ifdef _WIN32
  cv::VideoCapture cap(inputPath, cv::CAP_MSMF);
#else
  cv::VideoCapture cap(inputPath, cv::CAP_FFMPEG);
#endif

  if (!cap.isOpened())
  {
    std::cerr << "OpenCV Error: Could not open video file." << std::endl;
    return -1;
  }

  // encoding
  SimpleCodec codec;
  CodecIO codecIO;

  // 1. Get properties from the input video
  int frame_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
  int frame_height = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
  double fps = cap.get(cv::CAP_PROP_FPS);

  if (!codecIO.openWrite(outputPath, frame_width, frame_height, (float)fps, codec.getBlockSize()))
  {
    std::cerr << "Error: Could not open output file for writing." << std::endl;
    return -1;
  }

  EncodedResult currentResult;
  cv::Mat currentFrame;

  std::cout << "Encoding frames..." << std::endl;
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
  std::cout << "Success! File saved to " << outputPath << std::endl;

  return 0;
}
