// Origin: APD-MVS, Zeng et al., "Adaptive Patch Deformation for Textureless-Resilient
// Multi-View Stereo" (CVPR 2023), https://github.com/whoiszzj/APD-MVS. MIT License,
// Copyright (c) 2023 Zhaojie Zeng; see LICENSE in this directory. Imported at commit
// b105b0b of https://github.com/gaborpelesz/APD-MVS (upstream 95be7c9); every change
// since is in this repository's history.

#include "main.h"
#include "APD.h"
#include "apd_mvs.h"
#include "bench_timer.h"
#include "region_timer.h"

#include <stdexcept>

namespace apd {

// Debug images are written only when a debug folder is given (upstream forced
// Problem::show_medium_result true for every pass; the baseline ran with
// --no-debug-output, which left it false).
static bool no_debug_output = false;


// The problems pair.txt described, from the caller's view sets: { reference, sources... }.
void GenerateSampleList(const std::vector<std::vector<int>> &view_sets, const std::filesystem::path &debug_folder, std::vector<Problem> &problems)
{
	BENCH_PHASE("problem_list");
	problems.clear();

	int num_images = static_cast<int>(view_sets.size());

	for (int i = 0; i < num_images; ++i) {
		Problem problem;
		problem.index = i;
		problem.src_image_ids.clear();
		problem.ref_image_id = view_sets[i][0];

		if (!debug_folder.empty()) {
			problem.result_folder = debug_folder / ToFormatIndex(problem.ref_image_id);
			create_directories(problem.result_folder);
		}

		for (size_t j = 1; j < view_sets[i].size(); ++j) {
			problem.src_image_ids.push_back(view_sets[i][j]);
		}
		problems.push_back(problem);
	}
}

bool CheckImages(const std::vector<Problem> &problems) {
	BENCH_PHASE("scene_scan");
	if (problems.size() == 0) {
		std::cerr << "ERROR problems.size(): " << problems.size() << "\n";
		return false;
	}
	cv::Mat image = problems[0].scene->images[problems[0].ref_image_id];
	if (image.empty()) {
		std::cerr << "ERROR image empty\n";
		return false;
	}
	const int width = image.cols;
	const int height = image.rows;
	for (size_t i = 1; i < problems.size(); ++i) {
		image = problems[i].scene->images[problems[i].ref_image_id];
		if (image.cols != width) {
			std::cerr << "ERROR all images must be the same dimension\n";
			std::cerr << "width: " << image.cols << "!=" << width << "\n";
			return false;
		} else if (image.rows != height) {
			std::cerr << "ERROR all images must be the same dimension\n";
			std::cerr << "height: " << image.rows << "!=" << height << "\n";
			return false;
		}

	}
	return true;
}

int ComputeRoundNum(const std::vector<Problem> &problems) {
	BENCH_PHASE("scene_scan");
	if (problems.size() == 0) {
		return 0;
	}
	cv::Mat image = problems[0].scene->images[problems[0].ref_image_id];
	if (image.empty()) {
		return 0;
	}
	int max_size = MAX(image.cols, image.rows);
	int round_num = 1;
	while (max_size > 1000) {
		max_size /= 2;
		round_num++;
	}
	return round_num;
}


void ProcessProblem(const Problem &problem) {
	static const char *const pass_names[] = { "FIRST_INIT", "REFINE_INIT", "REFINE_ITER" };
	BENCH_PHASE("image_pass", "image=%08d pass=%s iter=%d", problem.ref_image_id,
	            pass_names[problem.params.state], problem.iteration);
	std::cout << "Processing image: " << std::setw(8) << std::setfill('0') << problem.ref_image_id << "..." << std::endl;
	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

	APD APD(problem);
	{
		APD_REGION("input_load");
		APD.InputInitialization();
	}
	if (InputHashEnabled()) {
		APD.HashInputs();
	}
	{
		APD_REGION("device_upload");
		APD.CudaSpaceInitialization();
		APD.SetDataPassHelperInCuda();
	}
	{
		BENCH_PHASE("patchmatch");
		APD.RunPatchMatch();
	}

	int width = APD.GetWidth(), height = APD.GetHeight();
	cv::Mat depth = cv::Mat(height, width, CV_32FC1);
	cv::Mat normal = cv::Mat(height, width, CV_32FC3);
	cv::Mat pixel_states = APD.GetPixelStates();
	{
	APD_REGION("result_readback");
	const float depth_min = APD.GetDepthMin();
	const float depth_max = APD.GetDepthMax();
	// pixels are independent: rows are split over OpenCV's thread pool (same per-pixel code)
	cv::parallel_for_(cv::Range(0, height), [&](const cv::Range &rows) {
		for (int r = rows.start; r < rows.end; ++r) {
			float *depth_row = depth.ptr<float>(r);
			cv::Vec3f *normal_row = normal.ptr<cv::Vec3f>(r);
			uchar *state_row = pixel_states.ptr<uchar>(r);
			for (int c = 0; c < width; ++c) {
				float4 plane_hypothesis = APD.GetPlaneHypothesis(r, c);
				depth_row[c] = plane_hypothesis.w;
				if (depth_row[c] < depth_min || depth_row[c] > depth_max) {
					depth_row[c] = 0;
					state_row[c] = UNKNOWN;
				}
				normal_row[c] = cv::Vec3f(plane_hypothesis.x, plane_hypothesis.y, plane_hypothesis.z);
			}
		}
	});
	}
	
	problem.scene->depths[problem.ref_image_id] = depth;
	problem.scene->depth_versions[problem.ref_image_id]++;
	problem.scene->normals[problem.ref_image_id] = normal;
	problem.scene->weaks[problem.ref_image_id] = pixel_states;
	problem.scene->selected_views[problem.ref_image_id] = APD.GetSelectedViews();


	if (problem.show_medium_result) {
		BENCH_PHASE("depthmap_write.debug");
		std::filesystem::path depth_img_path = problem.result_folder / ("depth_" + std::to_string(problem.iteration) + ".jpg");
		std::filesystem::path normal_img_path = problem.result_folder / ("normal_" + std::to_string(problem.iteration) + ".jpg");
		std::filesystem::path weak_img_path = problem.result_folder / ("weak_" + std::to_string(problem.iteration) + ".jpg");
		ShowDepthMap(depth_img_path, depth, APD.GetDepthMin(), APD.GetDepthMax());
		ShowNormalMap(normal_img_path, normal);
		ShowWeakImage(weak_img_path, pixel_states);
	}
	std::chrono::steady_clock::time_point end = std::chrono::steady_clock::now();
	std::cout << "Processing image: " << std::setw(8) << std::setfill('0') << problem.ref_image_id << " done!" << std::endl;
	std::cout << "Cost time: " << std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count() << " ms" << std::endl;
}

// The camera ReadCamera made from <id>_cam.txt, from the same values in memory.
static Camera MakeCamera(const cv::Matx33d &K_, const cv::Matx33d &R_, const cv::Vec3d &t_, float depth_min, float depth_max)
{
	Camera cam;
	for (int i = 0; i < 3; ++i) {
		for (int j = 0; j < 3; ++j) {
			cam.R[3 * i + j] = static_cast<float>(R_(i, j));
			cam.K[3 * i + j] = static_cast<float>(K_(i, j));
		}
		cam.t[i] = static_cast<float>(t_(i));
	}
	// compute camera center in world coord
	const auto &R = cam.R;
	const auto &t = cam.t;
	for (int j = 0; j < 3; ++j) {
		cam.c[j] = -float(double(R[0 + j])*double(t[0]) + double(R[3 + j])*double(t[1]) + double(R[6 + j])*double(t[2]));
	}
	cam.depth_min = depth_min;
	cam.depth_max = depth_max;
	return cam;
}

void Reconstruct(const SceneInput &input, std::vector<cv::Vec3f> &points, std::vector<cv::Vec3b> &colors)
{
	const int num_inputs = static_cast<int>(input.gray_images.size());
	if (input.color_images.size() != input.gray_images.size() || input.K.size() != input.gray_images.size() ||
		input.R.size() != input.gray_images.size() || input.t.size() != input.gray_images.size() ||
		input.depth_min.size() != input.gray_images.size() || input.depth_max.size() != input.gray_images.size()) {
		throw std::invalid_argument("APD-MVS: per-image inputs differ in length");
	}
	// Every source view needs a depth map of its own for geometric consistency
	// and fusion, so it must also be a reference (APD-MVS made every image one).
	std::vector<bool> is_reference(num_inputs, false);
	for (const auto &view_set : input.view_sets) {
		if (view_set.empty() || view_set[0] < 0 || view_set[0] >= num_inputs) {
			throw std::invalid_argument("APD-MVS: invalid view set");
		}
		is_reference[view_set[0]] = true;
	}
	for (const auto &view_set : input.view_sets) {
		if (view_set.size() > MAX_IMAGES) {
			throw std::invalid_argument("APD-MVS: more than " + std::to_string(MAX_IMAGES) + " views for reference " + std::to_string(view_set[0]));
		}
		for (size_t j = 1; j < view_set.size(); ++j) {
			if (view_set[j] < 0 || view_set[j] >= num_inputs || !is_reference[view_set[j]]) {
				throw std::invalid_argument("APD-MVS: source view " + std::to_string(view_set[j]) + " of reference " +
					std::to_string(view_set[0]) + " is not a reference view itself");
			}
		}
	}
	no_debug_output = input.debug_folder.empty();

	Scene scene;
	scene.images = input.gray_images;
	scene.color_images = input.color_images;
	for (int i = 0; i < num_inputs; ++i) {
		scene.cameras.push_back(MakeCamera(input.K[i], input.R[i], input.t[i], input.depth_min[i], input.depth_max[i]));
	}
	scene.depths.resize(num_inputs);
	scene.depth_versions.assign(num_inputs, 0);
	scene.normals.resize(num_inputs);
	scene.weaks.resize(num_inputs);
	scene.selected_views.resize(num_inputs);

	// generate problems
	std::vector<Problem> problems;
	GenerateSampleList(input.view_sets, input.debug_folder, problems);
	for (auto &problem : problems) {
		problem.scene = &scene;
	}
	if (!CheckImages(problems)) {
		throw std::invalid_argument("APD-MVS: all images must have the same size");
	}
	int num_images = problems.size();
	std::cout << "There are " << num_images << " problems needed to be processed!" << std::endl;

	int round_num = ComputeRoundNum(problems);

	std::cout << "Round nums: " << round_num << std::endl;
	int iteration_index = 0;
	for (int i = 0; i < round_num; ++i) {
		BENCH_PHASE("scale", "scale=%d", round_num - 1 - i);
		for (auto &problem : problems) {
			{
				auto &params = problem.params;
				if (i == 0) {
					params.state = FIRST_INIT;
					params.use_APD = false;
				}
				else {
					params.state = REFINE_INIT;
					params.use_APD = true;
					params.ransac_threshold = 0.01 - i * 0.00125;
					params.rotate_time = MIN(static_cast<int>(std::pow(2, i)), 4);
				}
				params.geom_consistency = false;
				params.max_iterations = 3;
				params.weak_peak_radius = 6;
			}
			problem.iteration = iteration_index;
			problem.show_medium_result = !no_debug_output;
			problem.scale_size = static_cast<int>(std::pow(2, round_num - 1 - i)); // scale 
			ProcessProblem(problem);
		}
		iteration_index++;
		for (int j = 0; j < 3; ++j) {
			for (auto &problem : problems) {
				{
					auto &params = problem.params;
					params.state = REFINE_ITER;
					if (i == 0) {
						params.use_APD = false;
					}
					else {
						params.use_APD = true;
						params.ransac_threshold = 0.01 - i * 0.00125;
						params.rotate_time = MIN(static_cast<int>(std::pow(2, i)), 4);
					}
					params.geom_consistency = true;
					params.max_iterations = 3;
					params.weak_peak_radius = MAX(4 - 2 * j, 2);
				}
				problem.iteration = iteration_index;
				problem.show_medium_result = !no_debug_output;
				problem.scale_size = static_cast<int>(std::pow(2, round_num - 1 - i)); // scale 
				ProcessProblem(problem);
			}
			iteration_index++;
		}
		std::cout << "Round: " << i << " done\n";
	}
	{
		// the device copies and the page-locked plane buffer are not needed by the fusion
		std::cout << "Device copies freed for room: " << scene.freed_image_arrays << " image and " << scene.freed_depth_arrays
			<< " depth copies (" << (scene.freed_bytes >> 20) << " MiB) in " << scene.passes_with_freeing << " of "
			<< scene.cache_clock << " passes" << std::endl;
		APD_REGION("cache.free");
		scene.ReleaseDeviceCache();
	}

	std::vector<PointList> PointCloud;
	{
		BENCH_PHASE("fusion");
		RunFusion(problems, PointCloud);
	}
	// The point and colour values ExportPointCloud wrote.
	points.clear();
	colors.clear();
	points.reserve(PointCloud.size());
	colors.reserve(PointCloud.size());
	for (const auto &point : PointCloud) {
		points.emplace_back(point.coord.x, point.coord.y, point.coord.z);
		colors.emplace_back(static_cast<uchar>(point.color.x), static_cast<uchar>(point.color.y), static_cast<uchar>(point.color.z));
	}
	std::cout << "All done\n";
}

} // namespace apd