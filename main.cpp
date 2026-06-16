#include <opencv2/opencv.hpp>
#include <filesystem>
#include <iostream>
#include <ctime>

#include "Codec.hpp"
#include "CodecIO.hpp"

namespace fs = std::filesystem;

void printUsage(const char *exeName)
{
  std::cout << "Usage: " << exeName << " <input_path> [output_path]\n"
            << "Example: " << exeName << " video.mp4 compressed.myvid --blocksize=16 --quantization-factor=10 --search-range=8\n";
}

const std::string keys =
    "{help h usage ? |      | show this message }"
    "{@input         |<none>| input video path }"
    "{@output        |      | output myvid path }"
    "{blocksize bs    |16    | macroblock size (e.g. 8, 16, 32) }"
    "{quantization-factor qf        |10    | residual quantization factor (1-255) }"
    "{search-range sr        |8     | motion search range in pixels }";

int main(int argc, char **argv)
{
  cv::CommandLineParser parser(argc, argv, keys);
  SimpleCodec codec;

  if (parser.has("help"))
  {
    parser.printMessage();
    return 0;
  }

  // 1. Basic Argument Validation
  if (argc < 2)
  {
    printUsage(argv[0]);
    return -1;
  }

  // -- -Parse Inputs-- -
  std::string inputPath = parser.get<std::string>("@input");

  if (parser.has("blocksize"))
  {
    int bs = parser.get<int>("blocksize");
    codec.setBlockSize(bs);
  }
  if (parser.has("quantization-factor"))
  {
    int qf = parser.get<int>("quantization-factor");
    codec.setResidualQuantization(qf);
  }
  if (parser.has("search-range"))
  {
    int sr = parser.get<int>("search-range");
    codec.setSearchRange(sr);
  }

  // Check for parsing errors
  if (!parser.check())
  {
    parser.printErrors();
    return -1;
  }

  // Determine Output Path logic
  std::string outputPath = parser.get<std::string>("@output");
  if (outputPath.empty())
  {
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

  std::clock_t start_time, end_time, acum_time = 0;
  long num_frames = 0;


  std::cout << "Encoding frames..." << std::endl;
  while (true)
  {
    cap >> currentFrame;
    if (currentFrame.empty())
    {
      break;
    }

    start_time = std::clock();
    
    currentResult = codec.encode(currentFrame);
    
    end_time = std::clock();
    acum_time += (end_time-start_time);
    num_frames++;

    codecIO.writeFrame(currentResult);
  }
  codecIO.close();
  std::cout << "Success! File saved to " << outputPath << std::endl;

  std::cout << "Average per frame encoding time (ticks): " << acum_time/num_frames << std::endl;

  return 0;
}
