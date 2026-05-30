#include <filesystem>

#include "CodecIO.hpp"
#include "SimpleCodec.hpp"

namespace fs = std::filesystem;

void printUsage(const char *exeName)
{
  std::cout << "Usage: " << exeName << " <input_path> [output_path]\n"
            << "Example: " << exeName << " video_comp.myvid video_comp.mp4\n";
}

int main(int argc, char **argv)
{
  // Basic Argument Validation
  if (argc < 2)
  {
    printUsage(argv[0]);
    return -1;
  }

  std::string inputPath = argv[1];
  std::string outputPath;

  // Determine Output Path
  if (argc >= 3)
  {
    outputPath = argv[2];
  }
  else
  {
    // Default: use input filename with .mp4 extension in directory of input path
    fs::path p(inputPath);
    outputPath = (p.parent_path() / p.stem()).string() + ".mp4";
  }

  // File Verification
  if (!fs::exists(inputPath))
  {
    std::cerr << "Error: Input file does not exist: " << inputPath << std::endl;
    return -1;
  }

  std::cout << "Input:  " << inputPath << std::endl;
  std::cout << "Output: " << outputPath << std::endl;

  // Initialize components
  CodecIO reader;
  std::unique_ptr<SimpleCodec> decoder;

  // Open the custom file
  // The reader fills internal variables (w, h, count) from the header
  if (!reader.openRead(inputPath))
  {
    std::cerr << "Error: Could not open the input file!" << std::endl;
    return -1;
  }

  // extract meta data
  int frame_width = reader.getWidth();
  int frame_height = reader.getHeight();
  int blockSize = reader.getBlockSize();
  float fps = reader.getFps();
  float delay = static_cast<int>(1000.0f / fps);
  
  // initalise the decode with the necceasry blockSize info
  decoder = std::make_unique<SimpleCodec>();
  decoder->setBlockSize(blockSize); 
  decoder->setWidth(frame_width);
  decoder->setHeight(frame_height);
  
  // writer for storing file as mp4
  cv::VideoWriter writer(outputPath,
                         cv::VideoWriter::fourcc('a', 'v', 'c', '1'),
                         fps,
                         cv::Size(frame_width, frame_height));

  if (!writer.isOpened())
  {
    std::cerr << "Could not open the output video file for writing\n";
    return -1;
  }

  // Playback/read Loop
  EncodedResult currentData;
  int frameIndex = 0;

  while (reader.readFrame(currentData))
  {
    // Decode the residual + motion vectors back into an 8-bit image
    cv::Mat displayFrame = decoder->decode(currentData);

    // writing decode file to avc1 file for convientent viewing
    writer.write(displayFrame);

    // UI: Show the frame and progress
    std::string status = "Frame: " + std::to_string(frameIndex) +
                         " / " + std::to_string(reader.getFrameCount());

    cv::putText(displayFrame, status, cv::Point(20, 30),
                cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);

    cv::imshow("MyCodec Custom Player", displayFrame);

    char key = (char)cv::waitKey(delay);
    if (key == 'q' || key == 27)
      break;

    frameIndex++;
  }

  return 0;
}