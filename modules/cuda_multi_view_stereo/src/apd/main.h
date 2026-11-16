// Origin: APD-MVS, Zeng et al., "Adaptive Patch Deformation for Textureless-Resilient
// Multi-View Stereo" (CVPR 2023), https://github.com/whoiszzj/APD-MVS. MIT License,
// Copyright (c) 2023 Zhaojie Zeng; see LICENSE in this directory. Imported at commit
// b105b0b of https://github.com/gaborpelesz/APD-MVS (upstream 95be7c9); every change
// since is in this repository's history.

#ifndef _MAIN_H_
#define _MAIN_H_
// Includes Opencv
#include <opencv2/calib3d/calib3d.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/opencv.hpp>
// Includes STD libs
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <map>
#include <memory>
#include <chrono>
#include <iomanip>
#include <unordered_set>
#include <cstdarg>
#include <random>
#include <unordered_map>

#include <filesystem>

#include <cuda_runtime.h>

namespace apd {

// Define some const var
#define MAX_IMAGES 32
#define NEIGHBOUR_NUM 9
#define MAX_SEARCH_RADIUS 4096
#define DEBUG_POINT_X 753
#define DEBUG_POINT_Y 259
//#define DEBUG_COST_LINE
//#define DEBUG_NEIGHBOUR

struct Camera {
	float K[9];
	float R[9];
	float t[3];
	float c[3];
	int height;
	int width;
	float depth_min;
	float depth_max;
};

struct PointList {
	float3 coord;
	float3 color;
};

enum RunState {
	FIRST_INIT,
	REFINE_INIT,
	REFINE_ITER,
};

enum PixelState {
	WEAK,
	STRONG,
	UNKNOWN
};

struct PatchMatchParams {
	int max_iterations = 3;
	int num_images = 5;
	float sigma_spatial = 5.0f;
	float sigma_color = 3.0f;
	int top_k = 4;
	float depth_min = 0.0f;
	float depth_max = 1.0f;
	bool geom_consistency = false;
	int strong_radius = 5;
	int strong_increment = 2;
	int weak_radius = 5;
	int weak_increment = 5;
	bool use_APD = true;
	int weak_peak_radius = 2;
	int rotate_time = 4;
	float ransac_threshold = 0.005;
	float geom_factor = 0.2f;
	RunState state;
};

// The inputs and the latest result of every image, indexed by image id. Each pass reads the
// results it needs from here and stores its own result back as soon as it is
// done, exactly as it read and wrote <dense_folder>/APD/<id>/{depths.dmb,
// normals.dmb,weak.bin,selected_views.bin} before.
struct Scene {
	// Inputs, what APD-MVS read from <dense_folder>/images and cams.
	std::vector<cv::Mat> images;          // CV_8UC1, as imread(IMREAD_GRAYSCALE)
	std::vector<cv::Mat> color_images;    // CV_8UC3, as imread(IMREAD_COLOR)
	std::vector<Camera> cameras;          // as ReadCamera, at the size of the images
	// Float copies of the images, filled on first use by InuputInitialization and
	// shared read-only by every later pass: each image converted once per run, and
	// resized once per scale.
	std::vector<cv::Mat> images_float;    // CV_32FC1, images[i] converted
	int images_scaled_size = 0;           // the scale_size images_scaled belongs to
	std::vector<cv::Mat> images_scaled;   // CV_32FC1, images_float[i] resized
	// Host buffers that never leave a pass, kept so that a pass reuses the previous
	// pass's memory instead of mapping (and zero-filling) fresh pages. Reallocated
	// only when the size changes.
	cv::Mat work_planes;                  // CV_32FC4, APD::plane_hypotheses_host
	cv::Mat work_neighbours_map;          // CV_32SC1, APD::neighbours_map_host
	// Results.
	std::vector<cv::Mat> depths;          // CV_32FC1
	std::vector<cv::Mat> normals;         // CV_32FC3
	std::vector<cv::Mat> weaks;           // CV_8UC1, PixelState
	std::vector<cv::Mat> selected_views;  // CV_32SC1
};

struct Problem {
	int index;
	int ref_image_id;
	std::vector<int> src_image_ids;
	Scene *scene = nullptr;
	std::filesystem::path result_folder;
	int scale_size = 1;
	PatchMatchParams params;
	bool show_medium_result = false;
	int iteration;
};

} // namespace apd

#endif // !_MAIN_H_
