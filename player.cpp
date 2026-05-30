#include <filesystem>

#include "CodecIO.hpp"
#include "SimpleCodec.hpp"

namespace fs = std::filesystem;

int main(int argc, char **argv)
{
  // 1. Find the Project Root
  fs::path root = fs::current_path();

  // Keep going up until we find the "out" folder
  // This allows the code to work whether you are in /build or /build/Debug
  while (!fs::exists(root / "out") && root.has_parent_path())
  {
    root = root.parent_path();
  }

  // 1. Initialize components
  CodecIO reader;
  std::unique_ptr<SimpleCodec> decoder;

  // 2. Open the custom file
  std::string filePath = "out/0558_com.myvid";
  // The reader fills internal variables (w, h, count) from the header
  if (!reader.openRead(root / filePath))
  {
    std::cerr << "Error: Could not open the codec file!" << std::endl;
    return -1;
  }

  std::cout<< "File loaded: " << filePath <<  std::endl;

  decoder = std::make_unique<SimpleCodec>(-1, reader.getBlockSize(), -1); // initalise the decode with the necceasry blockSize info

  float fps = reader.getFps();
  float delay = static_cast<int>(1000.0f / fps);

  // 3. Playback Loop
  EncodedResult currentData;
  int frameIndex = 0;

  while (reader.readFrame(currentData))
  {
    // Decode the residual + motion vectors back into an 8-bit image
    cv::Mat displayFrame = decoder->decode(currentData);

    // 4. UI: Show the frame and progress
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