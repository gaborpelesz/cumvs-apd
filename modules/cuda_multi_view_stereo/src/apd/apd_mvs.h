// Entry into the APD-MVS backend (see LICENSE in this directory for the origin
// of the code behind it). Only OpenCV and standard types cross this boundary,
// so the caller does not see APD-MVS's CUDA headers, macros or structs.

#ifndef APD_MVS_H
#define APD_MVS_H

#include <filesystem>
#include <vector>

#include <opencv2/core.hpp>

namespace apd {

struct SceneInput
{
	// Per image, indexed by image id. All images have the same size.
	std::vector<cv::Mat> gray_images;   // CV_8UC1, what APD-MVS read with IMREAD_GRAYSCALE
	std::vector<cv::Mat> color_images;  // CV_8UC3 BGR, what fusion read with IMREAD_COLOR
	std::vector<cv::Matx33d> K;         // intrinsics at the size of the images
	std::vector<cv::Matx33d> R;         // world-to-camera rotation
	std::vector<cv::Vec3d> t;           // world-to-camera translation
	std::vector<float> depth_min;       // depth range of the image as reference, final:
	std::vector<float> depth_max;       //   used as given, APD-MVS does not widen it

	// One per reference image, in processing order: { reference id, source ids... }.
	std::vector<std::vector<int>> view_sets;

	// Per-pass debug images go to <debug_folder>/<reference id>/; empty disables them.
	std::filesystem::path debug_folder;
};

// Runs APD-MVS's full schedule (all rounds and passes) and its fusion.
// Throws std::invalid_argument when the input does not satisfy APD-MVS's requirements.
void Reconstruct(const SceneInput &input, std::vector<cv::Vec3f> &points, std::vector<cv::Vec3b> &colors);

} // namespace apd

#endif // APD_MVS_H
