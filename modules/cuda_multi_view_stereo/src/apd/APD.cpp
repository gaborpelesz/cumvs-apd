// Origin: APD-MVS, Wang et al., "Adaptive Patch Deformation for Textureless-Resilient
// Multi-View Stereo" (CVPR 2023), https://github.com/whoiszzj/APD-MVS. MIT License,
// Copyright (c) 2023 Zhaojie Zeng; see LICENSE in this directory. Imported at commit
// b105b0b of https://github.com/gaborpelesz/APD-MVS (upstream 95be7c9); every change
// since is in this repository's history.

#include "APD.h"
#include "bench_timer.h"
#include "region_timer.h"

#include <algorithm>
#include <cstring>

namespace apd {

bool ReadBinMat(const std::filesystem::path &mat_path, cv::Mat &mat)
{
	std::ifstream in(mat_path, std::ios_base::binary);
	if (in.bad()) {
		std::cerr << "Error opening file: " << mat_path << std::endl;
		return false;
	}

	int version, rows, cols, type;
	in.read((char *)(&version), sizeof(int));
	in.read((char *)(&rows), sizeof(int));
	in.read((char *)(&cols), sizeof(int));
	in.read((char *)(&type), sizeof(int));

	if (version != 1) {
		in.close();
		std::cerr << "Version error: " << mat_path << std::endl;
		return false;
	}

	mat = cv::Mat(rows, cols, type);
	in.read((char *)mat.data, sizeof(char) * mat.step * mat.rows);
	in.close();
	return true;

}

bool WriteBinMat(const std::filesystem::path &mat_path, const cv::Mat &mat) {

	std::ofstream out(mat_path, std::ios_base::binary);
	if (out.bad()) {
		std::cout << "Error opening file: " << mat_path << std::endl;
		return false;
	}
	int version = 1;
	int rows = mat.rows;
	int cols = mat.cols;
	int type = mat.type();

	out.write((char *)&version, sizeof(int));
	out.write((char *)&rows, sizeof(int));
	out.write((char *)&cols, sizeof(int));
	out.write((char *)&type, sizeof(int));
	out.write((char *)mat.data, sizeof(char) * mat.step * mat.rows);
	out.close();
	return true;
}

bool ReadCamera(const std::filesystem::path &cam_path, Camera &cam)
{
	std::ifstream in(cam_path);
	if (in.bad()) {
		return false;
	}

	std::string line;
	in >> line;

	for (int i = 0; i < 3; ++i) {
		in >> cam.R[3 * i + 0] >> cam.R[3 * i + 1] >> cam.R[3 * i + 2] >> cam.t[i];
	}

	float tmp[4];
	in >> tmp[0] >> tmp[1] >> tmp[2] >> tmp[3];
	in >> line;

	for (int i = 0; i < 3; ++i) {
		in >> cam.K[3 * i + 0] >> cam.K[3 * i + 1] >> cam.K[3 * i + 2];
	}
	// compute camera center in world coord
	const auto &R = cam.R;
	const auto &t = cam.t;
	for (int j = 0; j < 3; ++j) {
		cam.c[j] = -float(double(R[0 + j])*double(t[0]) + double(R[3 + j])*double(t[1]) + double(R[6 + j])*double(t[2]));
	}
	// ====================================================================
	// TAT & ETH version read
	float depth_num;
	float interval;
	in >> cam.depth_min >> interval >> depth_num >> cam.depth_max;
	// ====================================================================
	////DTU version read
	//float depth_num = 192;
	//float interval;
	//in >> cam.depth_min >> interval;
	//cam.depth_max = interval * depth_num + cam.depth_min;
	////====================================================================
	in.close();
	return true;;
}

bool ShowDepthMap(const std::filesystem::path &depth_path, const cv::Mat& depth, float depth_min, float depth_max)
{
	const float deltaDepth = depth_max - depth_min;
	// save image
	cv::Mat result_img(depth.size(), CV_8UC3, cv::Scalar(0, 0, 0));
	for (int i = 0; i < depth.cols; i++) {
		for (int j = 0; j < depth.rows; j++) {
			if (depth.at<float>(j, i) < depth_min || depth.at<float>(j, i) > depth_max || isnan(depth.at<float>(j, i))) {
				continue;
			}
			float pixel_val = (depth_max - depth.at<float>(j, i)) / deltaDepth;
			if (pixel_val > 1) {
				pixel_val = 1;
			}
			if (pixel_val < 0) {
				pixel_val = 0;
			}
			pixel_val = pixel_val * 255;
			if (pixel_val>255) {
				pixel_val = 255;
			}
			else if (pixel_val<0) {
				pixel_val = 0;
			}
			auto &pixel = result_img.at<cv::Vec3b>(j, i);
			if (pixel_val <= 51)
			{
				pixel[0] = 255;
				pixel[1] = pixel_val * 5;
				pixel[2] = 0;
			}
			else if (pixel_val <= 102)
			{
				pixel_val -= 51;
				pixel[0] = 255 - pixel_val * 5;
				pixel[1] = 255;
				pixel[2] = 0;
			}
			else if (pixel_val <= 153)
			{
				pixel_val -= 102;
				pixel[0] = 0;
				pixel[1] = 255;
				pixel[2] = pixel_val * 5;
			}
			else if (pixel_val <= 204)
			{
				pixel_val -= 153;
				pixel[0] = 0;
				pixel[1] = 255 - static_cast<unsigned char>(pixel_val * 128.0 / 51 + 0.5);
				pixel[2] = 255;
			}
			else if (pixel_val <= 255)
			{
				pixel_val -= 204;
				pixel[0] = 0;
				pixel[1] = 127 - static_cast<unsigned char>(pixel_val * 127.0 / 51 + 0.5);
				pixel[2] = 255;
			}
			
		}
	}
	cv::imwrite(depth_path.string(), result_img);
	return true;
}

bool ShowNormalMap(const std::filesystem::path &normal_path, const cv::Mat &normal)
{
	if (normal.empty()) {
		return false;
	}
	cv::Mat normalized_normal = normal.clone();
	for (int i = 0; i < normalized_normal.rows; i++) {
		for (int j = 0; j < normalized_normal.cols; j++) {
			cv::Vec3f normal_val = normalized_normal.at<cv::Vec3f>(i, j);
			float norm = sqrt(pow(normal_val[0], 2) + pow(normal_val[1], 2) + pow(normal_val[2], 2));
			if (norm == 0) {
				normalized_normal.at<cv::Vec3f>(i, j) = cv::Vec3f(0, 0, 0);
			}
			else {
				normalized_normal.at<cv::Vec3f>(i, j) = normal_val / norm;
			}
		}
	}

	cv::Mat img(normalized_normal.size(), CV_8UC3, cv::Scalar(0.f, 0.f, 0.f));
	normalized_normal.convertTo(img, img.type(), 255.f / 2.f, 255.f / 2.f);
	cv::imwrite(normal_path.string(), img);
	return true;
}

bool ShowWeakImage(const std::filesystem::path &weak_path, const cv::Mat &weak) {
	// show image
	if (weak.empty()) {
		return false;
	}
	const int width = weak.cols;
	const int height = weak.rows;
	cv::Mat weak_info_image(height, width, CV_8UC3);
	for (int r = 0; r < height; ++r) {
		for (int c = 0; c < width; ++c) {
			switch (weak.at<uchar>(r, c))
			{
			case WEAK:
				weak_info_image.at<cv::Vec3b>(r, c) = cv::Vec3b(255, 255, 255);
				break;
			case STRONG:
				weak_info_image.at<cv::Vec3b>(r, c) = cv::Vec3b(0, 255, 0);
				break;
			case UNKNOWN:
				weak_info_image.at<cv::Vec3b>(r, c) = cv::Vec3b(0, 0, 255);
				break;
			}
		}
	}
	// save
	cv::imwrite(weak_path.string(), weak_info_image);
	return true;
}

bool ExportPointCloud(const std::filesystem::path& point_cloud_path, std::vector<PointList>& pointcloud)
{
	std::ofstream out(point_cloud_path, std::ios::binary);
	if (out.bad()) {
		return false;
	}

	out << "ply\n";
	out << "format binary_little_endian 1.0\n";
	out << "element vertex " << int(pointcloud.size()) << "\n";
	out << "property float x\n";
	out << "property float y\n";
	out << "property float z\n";
	out << "property uchar red\n";
	out << "property uchar green\n";
	out << "property uchar blue\n";
	out << "end_header\n";

	for (size_t idx = 0; idx < pointcloud.size(); idx++)
	{
		float px = pointcloud[idx].coord.x;
		float py = pointcloud[idx].coord.y;
		float pz = pointcloud[idx].coord.z;


		cv::Vec3b pixel;
		pixel[0] = static_cast<uchar>(pointcloud[idx].color.x);
		pixel[1] = static_cast<uchar>(pointcloud[idx].color.y);
		pixel[2] = static_cast<uchar>(pointcloud[idx].color.z);

		out.write((char *)&px, sizeof(float));
		out.write((char *)&py, sizeof(float));
		out.write((char *)&pz, sizeof(float));

		out.write((char *)&pixel[2], sizeof(uchar));
		out.write((char *)&pixel[1], sizeof(uchar));
		out.write((char *)&pixel[0], sizeof(uchar));
	}
	out.close();
	return true;
}

void StringAppendV(std::string* dst, const char* format, va_list ap) {
	// First try with a small fixed size buffer.
	static const int kFixedBufferSize = 1024;
	char fixed_buffer[kFixedBufferSize];

	// It is possible for methods that use a va_list to invalidate
	// the data in it upon use.  The fix is to make a copy
	// of the structure before using it and use that copy instead.
	va_list backup_ap;
	va_copy(backup_ap, ap);
	int result = vsnprintf(fixed_buffer, kFixedBufferSize, format, backup_ap);
	va_end(backup_ap);

	if (result < kFixedBufferSize) {
		if (result >= 0) {
			// Normal case - everything fits.
			dst->append(fixed_buffer, result);
			return;
		}

#ifdef _MSC_VER
		// Error or MSVC running out of space.  MSVC 8.0 and higher
		// can be asked about space needed with the special idiom below:
		va_copy(backup_ap, ap);
		result = vsnprintf(nullptr, 0, format, backup_ap);
		va_end(backup_ap);
#endif

		if (result < 0) {
			// Just an error.
			return;
		}
	}

	// Increase the buffer size to the size requested by vsnprintf,
	// plus one for the closing \0.
	const int variable_buffer_size = result + 1;
	std::unique_ptr<char> variable_buffer(new char[variable_buffer_size]);

	// Restore the va_list before we use it again.
	va_copy(backup_ap, ap);
	result =
		vsnprintf(variable_buffer.get(), variable_buffer_size, format, backup_ap);
	va_end(backup_ap);

	if (result >= 0 && result < variable_buffer_size) {
		dst->append(variable_buffer.get(), result);
	}
}

std::string StringPrintf(const char* format, ...) {
	va_list ap;
	va_start(ap, format);
	std::string result;
	StringAppendV(&result, format, ap);
	va_end(ap);
	return result;
}

void CudaSafeCall(const cudaError_t error, const char* call, const std::string& file,
	const int line) {
	if (error == cudaSuccess) {
		return;
	}
	if (error == cudaErrorMemoryAllocation) {
		if (std::strncmp(call, "cudaHostAlloc", 13) == 0) {
			// page-locked host memory, not device memory
			std::cerr << StringPrintf("cannot allocate memory: page-locked host allocation failed (cudaErrorMemoryAllocation) in %s in %s at line %i",
				call, file.c_str(), line)
				<< std::endl;
		}
		else {
			size_t free_bytes = 0, total_bytes = 0;
			cudaMemGetInfo(&free_bytes, &total_bytes);
			std::cerr << StringPrintf("CUDA error: out of memory (cudaErrorMemoryAllocation) in %s in %s at line %i; device memory free %zu MiB of %zu MiB",
				call, file.c_str(), line, free_bytes >> 20, total_bytes >> 20)
				<< std::endl;
		}
		exit(EXIT_FAILURE);
	}
	// not an allocation failure: the call is not printed, so that the message cannot read as
	// one (an earlier kernel's error is reported by whichever call comes next)
	std::cerr << StringPrintf("%s (%s) in %s at line %i", cudaGetErrorString(error), cudaGetErrorName(error),
		file.c_str(), line)
		<< std::endl;
	exit(EXIT_FAILURE);
}

void CudaCheckError(const char* file, const int line) {
	cudaError error = cudaGetLastError();
	if (error != cudaSuccess) {
		std::cerr << StringPrintf("cudaCheckError() failed at %s:%i : %s", file,
			line, cudaGetErrorString(error))
			<< std::endl;
		exit(EXIT_FAILURE);
	}

	// More careful checking. However, this will affect performance.
	// Comment away if needed.
	error = cudaDeviceSynchronize();
	if (cudaSuccess != error) {
		std::cerr << StringPrintf("cudaCheckError() with sync failed at %s:%i : %s",
			file, line, cudaGetErrorString(error))
			<< std::endl;
		std::cerr
			<< "This error is likely caused by the graphics card timeout "
			"detection mechanism of your operating system. Please refer to "
			"the FAQ in the documentation on how to solve this problem."
			<< std::endl;
		exit(EXIT_FAILURE);
	}
}

std::string ToFormatIndex(int index) {
	std::stringstream ss;
	ss << std::setw(8) << std::setfill('0') << index;
	return ss.str();
}

APD::APD(const Problem &problem) {
	params_host = problem.params;
	this->problem = problem;
}

APD::~APD() {
	APD_REGION("pass.free");
	// plane_hypotheses_host points into Scene::work_planes, which outlives the pass
	// free images (the arrays belong to Scene::image_arrays and outlive the pass)
	{
		for (int i = 0; i < num_images; ++i) {
			cudaDestroyTextureObject(texture_objects_host.images[i]);
		}
		cudaFree(texture_objects_cuda);
	}
	// may free depths (the arrays belong to Scene::depth_arrays)
	if (params_host.geom_consistency) {
		for (int i = 0; i < num_images; ++i) {
			cudaDestroyTextureObject(texture_depths_host.images[i]);
		}
		cudaFree(texture_depths_cuda);
	}
	cudaFree(cameras_cuda);
	cudaFree(plane_hypotheses_cuda);
	cudaFree(fit_plane_hypotheses_cuda);
	cudaFree(costs_cuda);
	cudaFree(rand_states_cuda);
	cudaFree(selected_views_cuda);
	cudaFree(params_cuda);
	cudaFree(helper_cuda);
	cudaFree(neighbours_cuda);
	cudaFree(neigbours_map_cuda);
	cudaFree(weak_info_cuda);
	cudaFree(weak_reliable_cuda);
	cudaFree(view_weight_cuda);
	cudaFree(weak_nearest_strong);
	cudaFree(column_nearest_strong);
#ifdef DEBUG_COST_LINE
	cudaFree(weak_ncc_cost_cuda);
#endif // DEBUG_COST_LINE

}

// The float image of scene image `id`, converted on first use and then shared.
static const cv::Mat &FloatImage(Scene &scene, int id)
{
	if (scene.images_float.size() != scene.images.size()) {
		scene.images_float.resize(scene.images.size());
	}
	cv::Mat &image_float = scene.images_float[id];
	if (image_float.empty()) {
		cv::Mat_<uint8_t> image_uint = scene.images[id];
		image_uint.convertTo(image_float, CV_32FC1);
	}
	return image_float;
}

void APD::InputInitialization() {
	APD_REGION_BEGIN(region_convert, "in.convert");
	images.clear();
	cameras.clear();
	// =================================================
	// read ref image and src images
	// ref
	{ 
		const cv::Mat &image_float = FloatImage(*problem.scene, problem.ref_image_id);
		images.push_back(image_float);
		width = image_float.cols;
		height = image_float.rows;
	}
	// src
	for (const auto &src_idx : problem.src_image_ids) {
		images.push_back(FloatImage(*problem.scene, src_idx));
		// assert: images_float.cols == width;
		// assert: images_float.rows == height;
	}
	if (images.size() > MAX_IMAGES) {
		std::cerr << "Can't process so much images: " << images.size() << std::endl;
		exit(EXIT_FAILURE);
	}
	APD_REGION_END(region_convert);
	// =================================================
	APD_REGION_BEGIN(region_cameras, "in.cameras");
	// read ref camera and src camera
	// ref
	{
		Camera cam = problem.scene->cameras[problem.ref_image_id];
		cam.width = width;
		cam.height = height;
		cameras.push_back(cam);
	}
	// src
	for (const auto &src_idx : problem.src_image_ids) {
		Camera cam = problem.scene->cameras[src_idx];
		cam.width = width;
		cam.height = height;
		cameras.push_back(cam);
	}
	// =================================================
	// set some params
	// the caller's depth range, used as given (APD-MVS widened it here by x0.6 / x1.2)
	params_host.depth_min = cameras[0].depth_min;
	params_host.depth_max = cameras[0].depth_max;
	params_host.num_images = (int)images.size();
	num_images = (int)images.size();
	// =================================================
	std::cout << "Read images and camera done\n";
	std::cout << "Depth range: " << params_host.depth_min << " " << params_host.depth_max << std::endl;
	std::cout << "Num images: " << params_host.num_images << std::endl;
	APD_REGION_END(region_cameras);
	// =================================================
	APD_REGION_BEGIN(region_resize, "in.resize");
	// scale images
	Scene &scene = *problem.scene;
	if (scene.images_scaled_size != problem.scale_size) {
		scene.images_scaled.assign(scene.images.size(), cv::Mat());
		scene.images_scaled_size = problem.scale_size;
	}
	if (problem.scale_size != 1) {
		for (int i = 0; i < num_images; ++i) {
			const int image_id = (i == 0) ? problem.ref_image_id : problem.src_image_ids[i - 1];
			const float factor = 1.0f / (float)(problem.scale_size);
			const int new_cols = std::round(images[i].cols * factor);
			const int new_rows = std::round(images[i].rows * factor);

			const float scale_x = new_cols / static_cast<float>(images[i].cols);
			const float scale_y = new_rows / static_cast<float>(images[i].rows);

			cv::Mat &scaled_image = scene.images_scaled[image_id];
			if (scaled_image.empty()) {
				cv::Mat_<float> scaled_image_float;
				cv::resize(images[i], scaled_image_float, cv::Size(new_cols, new_rows), 0, 0, cv::INTER_LINEAR);
				scaled_image = scaled_image_float;
			}
			images[i] = scaled_image;

			width = scaled_image.cols;
			height = scaled_image.rows;

			cameras[i].K[0] *= scale_x;
			cameras[i].K[2] *= scale_x;
			cameras[i].K[4] *= scale_y;
			cameras[i].K[5] *= scale_y;
			cameras[i].width = width;
			cameras[i].height = height;
		}
		std::cout << "Scale images and cameras done\n";
	}
	std::cout << "Image size: " << width << " * " << height << std::endl;
	APD_REGION_END(region_resize);
	// =================================================
	APD_REGION_BEGIN(region_geom_depths, "in.geom_depths");
	// read depth form geom consistency
	if (params_host.geom_consistency) {
		depths.clear();
		// read only (uploaded, never written), so the scene's matrices are shared, not cloned;
		// RescaleMatToTargetSize gives the header a new matrix and leaves the scene's untouched
		depths.push_back(problem.scene->depths[problem.ref_image_id]);
		for (const auto &src_idx : problem.src_image_ids) {
			depths.push_back(problem.scene->depths[src_idx]);
		}
		for (auto &depth : depths) {
			if (depth.cols != width || depth.rows != height) {
				RescaleMatToTargetSize<float>(depth, depth, cv::Size(width, height));
			}
		}

	}
	APD_REGION_END(region_geom_depths);
	// =================================================
	APD_REGION_BEGIN(region_weak, "in.weak");
	// read weak info
	if (params_host.use_APD) {
		if (problem.scene->weaks[problem.ref_image_id].empty()) {
			std::cerr << "Can't find weak info of image " << ToFormatIndex(problem.ref_image_id) << std::endl;
			exit(EXIT_FAILURE);
		}
		weak_info_host = problem.scene->weaks[problem.ref_image_id].clone();
		if (weak_info_host.cols != width || weak_info_host.rows != height) {
			std::cerr << "Weak info doesn't match the images' size!\n";
			APD_REGION_BEGIN(region_upsample_weak, "in.upsample.weak");
			RescaleMatToTargetSize<uchar>(weak_info_host, weak_info_host, cv::Size(width, height));
			APD_REGION_END(region_upsample_weak);
			std::cout << "Scale done\n";
		}
		
		// reused buffer: every pixel is written, 0 where the map was zero-initialized before
		problem.scene->work_neighbours_map.create(weak_info_host.size(), CV_32SC1);
		neighbours_map_host = problem.scene->work_neighbours_map;
		weak_count = 0;
		for (int r = 0; r < weak_info_host.rows; ++r) {
			const uchar *weak_row = weak_info_host.ptr<uchar>(r);
			int *map_row = neighbours_map_host.ptr<int>(r);
			for (int c = 0; c < weak_info_host.cols; ++c) {
				// point is weak
				if (weak_row[c] == WEAK) {
					map_row[c] = weak_count;
					weak_count++;
				}
				else {
					map_row[c] = 0;
				}
			}
		}
		std::cout << "Weak count: " << weak_count << " / " << weak_info_host.cols * weak_info_host.rows << " = " << (float)weak_count / (float)(weak_info_host.cols * weak_info_host.rows) * 100 << "%" << std::endl;
	}
	else {
		weak_info_host = cv::Mat::zeros(height, width, CV_8UC1);
		weak_count = 0;
		for (int r = 0; r < weak_info_host.rows; ++r) {
			for (int c = 0; c < weak_info_host.cols; ++c) {
				weak_info_host.at<uchar>(r, c) = STRONG;
			}
		}
	}
	APD_REGION_END(region_weak);
	// =================================================
	APD_REGION_BEGIN(region_planes, "in.planes");
	// reused buffer; FIRST_INIT uploads it unfilled, as before (RandomInitialization writes
	// every plane before reading it in that state)
	{
		Scene &scene = *problem.scene;
		const size_t count = (size_t)cameras[0].height * cameras[0].width;
		if (scene.work_planes_count != count) {
			if (scene.work_planes) {
				cudaFreeHost(scene.work_planes);
			}
			CUDA_SAFE_CALL(cudaHostAlloc((void **)&scene.work_planes, count * sizeof(float4), cudaHostAllocDefault));
			scene.work_planes_count = count;
		}
		plane_hypotheses_host = scene.work_planes;
	}
	if (params_host.state == FIRST_INIT) {
		selected_views_host = cv::Mat::zeros(height, width, CV_32SC1);
	}
	else {
		// input plane hypotheses from existed result
		// read only, so shared, not cloned (see in.geom_depths)
		cv::Mat depth = problem.scene->depths[problem.ref_image_id];
		cv::Mat normal = problem.scene->normals[problem.ref_image_id];
		if (depth.cols != width || depth.rows != height || normal.cols != width || normal.rows != height) {
			std::cerr << "Depth and Normal doesn't match the images' size!\n";
			APD_REGION_BEGIN(region_upsample_depth_normal, "in.upsample.depth_normal");
			RescaleMatToTargetSize<float>(depth, depth, cv::Size2i(width, height));
			RescaleMatToTargetSize<cv::Vec3f>(normal, normal, cv::Size2i(width, height));
			APD_REGION_END(region_upsample_depth_normal);
		}
		APD_REGION_BEGIN(region_plane_fill, "in.plane_fill");
		// row by row, in memory order (the same values, each written once)
		for (int row = 0; row < height; ++row) {
			const float *depth_row = depth.ptr<float>(row);
			const cv::Vec3f *normal_row = normal.ptr<cv::Vec3f>(row);
			float4 *plane_row = plane_hypotheses_host + row * width;
			for (int col = 0; col < width; ++col) {
				plane_row[col].w = depth_row[col];
				plane_row[col].x = normal_row[col][0];
				plane_row[col].y = normal_row[col][1];
				plane_row[col].z = normal_row[col][2];
			}
		}
		APD_REGION_END(region_plane_fill);
		{
			selected_views_host = problem.scene->selected_views[problem.ref_image_id].clone();
			if (selected_views_host.cols != width || selected_views_host.rows != height) {
				std::cerr << "Select view doesn't match the images' size!\n";
				APD_REGION_BEGIN(region_upsample_views, "in.upsample.views");
				RescaleMatToTargetSize<unsigned int>(selected_views_host, selected_views_host, cv::Size2i(width, height));
				APD_REGION_END(region_upsample_views);
			}
		}
	}
	APD_REGION_END(region_planes);
	// =================================================
}

// ---- device copies of the views: bounded by the free device memory ----

// Device bytes of a pass's own buffers per pixel (CudaSpaceInitialization, "up.buffers"):
// costs, curand states, selected views, view weights, two plane buffers, weak info, weak
// reliable, nearest strong points (short2 + signed char), neighbour map.
static constexpr size_t kPassBytesPerPixel = sizeof(float) + sizeof(curandState) + sizeof(unsigned int) +
	MAX_IMAGES * sizeof(uchar) + 2 * sizeof(float4) + 2 * sizeof(uchar) + sizeof(short2) + sizeof(signed char) + sizeof(int);
// Kept free on top of the pass's arrays and buffers: allocation rounding of the pass's ~20
// allocations, the skip-ahead tables' growth (33 MB at 6220 x 4141) and the driver's own
// allocations at a kernel's first launch.
static constexpr size_t kDeviceReserve = size_t(384) << 20;

// Device bytes of an array of this shape: measured when the first one was allocated, else
// the texel bytes rounded up to 2 MiB.
static size_t ArrayFootprint(const Scene &scene, int width, int height, int texel_bytes)
{
	const auto it = scene.array_footprint.find(std::make_tuple(width, height, texel_bytes));
	if (it != scene.array_footprint.end()) {
		return it->second;
	}
	const size_t granule = size_t(2) << 20;
	return ((size_t)width * height * texel_bytes + granule - 1) / granule * granule;
}

// cudaMallocArray of a view's image or depth copy; the first array of each shape records the
// device bytes it took (at least its texel bytes).
static void MallocArrayMeasured(Scene &scene, cudaArray **array, const cudaChannelFormatDesc &desc, int width, int height)
{
	const int texel_bytes = (desc.x + desc.y + desc.z + desc.w) / 8;
	const auto key = std::make_tuple(width, height, texel_bytes);
	const bool measure = scene.array_footprint.find(key) == scene.array_footprint.end();
	size_t free_before = 0, free_after = 0, total = 0;
	if (measure) {
		CUDA_SAFE_CALL(cudaMemGetInfo(&free_before, &total));
	}
	CUDA_SAFE_CALL(cudaMallocArray(array, &desc, width, height));
	if (measure) {
		CUDA_SAFE_CALL(cudaMemGetInfo(&free_after, &total));
		const size_t nominal = (size_t)width * height * texel_bytes;
		const size_t used = free_before > free_after ? free_before - free_after : 0;
		scene.array_footprint[key] = std::max(nominal, used);
	}
}

void APD::MakeDeviceRoom(bool images_u8)
{
	Scene &scene = *problem.scene;
	const size_t nviews = scene.images.size();
	scene.image_last_use.resize(nviews, 0);
	scene.depth_last_use.resize(nviews, 0);
	if (params_host.geom_consistency) {
		scene.depth_arrays.resize(nviews);
	}
	const unsigned long long now = ++scene.cache_clock;
	const int image_texel = images_u8 ? 1 : 4;

	// bytes this pass still has to allocate: its views' missing copies and its own buffers
	std::vector<char> in_pass(nviews, 0);
	size_t missing = 0;
	for (int i = 0; i < num_images; ++i) {
		const int view = (i == 0) ? problem.ref_image_id : problem.src_image_ids[i - 1];
		in_pass[view] = 1;
		if (scene.image_arrays[view] == nullptr) {
			missing += ArrayFootprint(scene, width, height, image_texel);
		}
		if (params_host.geom_consistency) {
			const Scene::DepthArray &cached = scene.depth_arrays[view];
			if (cached.array == nullptr || cached.width != width || cached.height != height) {
				missing += ArrayFootprint(scene, width, height, 4);
			}
		}
	}
	const size_t length = (size_t)width * height;
	const size_t need = missing + length * kPassBytesPerPixel + (size_t)weak_count * NEIGHBOUR_NUM * sizeof(short2) + kDeviceReserve;
	size_t free_bytes = 0, total_bytes = 0;
	CUDA_SAFE_CALL(cudaMemGetInfo(&free_bytes, &total_bytes));

	if (need > free_bytes) {
		// Free copies of views outside this pass: first depth copies that are replaced on their
		// next use anyway (other size, or the view's depth has changed since the upload), then
		// the least recently used copies. Each is uploaded again, with the same values, by the
		// next pass that uses its view.
		struct Candidate {
			int order;
			unsigned long long last_use;
			int view;
			int depth;
		};
		std::vector<Candidate> candidates;
		for (int view = 0; view < (int)nviews; ++view) {
			if (in_pass[view]) {
				continue;
			}
			if (view < (int)scene.depth_arrays.size() && scene.depth_arrays[view].array != nullptr) {
				const Scene::DepthArray &cached = scene.depth_arrays[view];
				const bool other_size = cached.width != width || cached.height != height;
				const bool replaced = cached.version != scene.depth_versions[view];
				candidates.push_back({ other_size ? 0 : (replaced ? 1 : 2), scene.depth_last_use[view], view, 1 });
			}
			if (scene.image_arrays[view] != nullptr) {
				candidates.push_back({ 2, scene.image_last_use[view], view, 0 });
			}
		}
		std::sort(candidates.begin(), candidates.end(), [](const Candidate &a, const Candidate &b) {
			return std::tie(a.order, a.last_use, a.view, a.depth) < std::tie(b.order, b.last_use, b.view, b.depth);
		});
		size_t freed = 0;
		int freed_images = 0, freed_depths = 0;
		for (const Candidate &candidate : candidates) {
			if (need <= free_bytes + freed) {
				break;
			}
			if (candidate.depth) {
				Scene::DepthArray &cached = scene.depth_arrays[candidate.view];
				freed += ArrayFootprint(scene, cached.width, cached.height, 4);
				cudaFreeArray(cached.array);
				cached = Scene::DepthArray();
				freed_depths++;
			}
			else {
				freed += ArrayFootprint(scene, width, height, image_texel);
				cudaFreeArray(scene.image_arrays[candidate.view]);
				scene.image_arrays[candidate.view] = nullptr;
				freed_images++;
			}
		}
		scene.freed_image_arrays += freed_images;
		scene.freed_depth_arrays += freed_depths;
		scene.freed_bytes += freed;
		scene.passes_with_freeing += (freed_images + freed_depths) > 0;
		std::cout << "Device memory: pass needs " << (need >> 20) << " MiB, " << (free_bytes >> 20) << " MiB free; freed "
			<< freed_images << " image and " << freed_depths << " depth copies of other views (" << (freed >> 20) << " MiB)"
			<< (need > free_bytes + freed ? ", still short" : "") << std::endl;
	}
	for (int i = 0; i < num_images; ++i) {
		const int view = (i == 0) ? problem.ref_image_id : problem.src_image_ids[i - 1];
		scene.image_last_use[view] = now;
		if (params_host.geom_consistency) {
			scene.depth_last_use[view] = now;
		}
	}
}

void APD::CudaSpaceInitialization() {
	// =================================================
	// move images to gpu
	APD_REGION_BEGIN(region_images, "up.images");
	Scene &scene = *problem.scene;
	// the images of a scale never change: each view's array is uploaded by the first pass
	// that uses it at this scale and shared by the later ones
	if (scene.image_arrays_scale != problem.scale_size) {
		APD_REGION("up.cache_free");
		scene.ReleaseImageArrays();
		scene.image_arrays_scale = problem.scale_size;
	}
	scene.image_arrays.resize(scene.images.size(), nullptr);
	// native scale: 8-bit arrays filled from the 8-bit scene image (CUMVS's 8-bit image textures);
	// the kernels fetch through FetchRef / FetchSrc<true>
	const bool images_u8 = ImagesAreU8();
	MakeDeviceRoom(images_u8);
	for (int i = 0; i < num_images; ++i) {
		const int view = (i == 0) ? problem.ref_image_id : problem.src_image_ids[i - 1];
		cudaArray *&cached = scene.image_arrays[view];
		if (cached == nullptr) {
			if (images_u8) {
				const cv::Mat &image_u8 = scene.images[view];
				cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(8, 0, 0, 0, cudaChannelFormatKindUnsigned);
				{ APD_REGION("up.alloc"); MallocArrayMeasured(scene, &cached, channelDesc, width, height); }
				{ APD_REGION("up.copy"); CUDA_SAFE_CALL(cudaMemcpy2DToArray(cached, 0, 0, image_u8.ptr<uchar>(), image_u8.step[0], width * sizeof(uchar), height, cudaMemcpyHostToDevice)); }
			} else {
				cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
				{ APD_REGION("up.alloc"); MallocArrayMeasured(scene, &cached, channelDesc, width, height); }
				{ APD_REGION("up.copy"); CUDA_SAFE_CALL(cudaMemcpy2DToArray(cached, 0, 0, images[i].ptr<float>(), images[i].step[0], width * sizeof(float), height, cudaMemcpyHostToDevice)); }
			}
		}
		cuArray[i] = cached;
		struct cudaResourceDesc resDesc;
		memset(&resDesc, 0, sizeof(cudaResourceDesc));
		resDesc.resType = cudaResourceTypeArray;
		resDesc.res.array.array = cuArray[i];
		struct cudaTextureDesc texDesc;
		memset(&texDesc, 0, sizeof(cudaTextureDesc));
		texDesc.addressMode[0] = cudaAddressModeWrap;
		texDesc.addressMode[1] = cudaAddressModeWrap;
		texDesc.filterMode = (i == 0 ? cudaFilterModePoint : cudaFilterModeLinear);  // reference: fetched only at texel centres
		// 8-bit sources are filtered, so they are read as normalized float (FetchSrc scales back to 0..255);
		// the 8-bit reference is read as its stored integer
		texDesc.readMode = (images_u8 && i != 0) ? cudaReadModeNormalizedFloat : cudaReadModeElementType;
		texDesc.normalizedCoords = 0;
		{ APD_REGION("up.texobj"); CUDA_SAFE_CALL(cudaCreateTextureObject(&(texture_objects_host.images[i]), &resDesc, &texDesc, NULL)); }
	}
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)&texture_objects_cuda, sizeof(cudaTextureObjects))); }
	{ APD_REGION("up.copy"); CUDA_SAFE_CALL(cudaMemcpy(texture_objects_cuda, &texture_objects_host, sizeof(cudaTextureObjects), cudaMemcpyHostToDevice)); }
	APD_REGION_END(region_images);
	// may move depths to gpu
	APD_REGION_BEGIN(region_depths, "up.depths");
	if (params_host.geom_consistency) {
		scene.depth_arrays.resize(scene.images.size());
		for (int i = 0; i < num_images; ++i) {
			int height = depths[i].rows;
			int width = depths[i].cols;
			// a view's depth array is uploaded again only when the scene's depth of that view
			// was replaced since the last upload (or the size differs)
			const int view = (i == 0) ? problem.ref_image_id : problem.src_image_ids[i - 1];
			Scene::DepthArray &cached = scene.depth_arrays[view];
			if (cached.array != nullptr && (cached.width != width || cached.height != height)) {
				APD_REGION("up.cache_free");
				cudaFreeArray(cached.array);
				cached = Scene::DepthArray();
			}
			if (cached.array == nullptr) {
				cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 0, 0, 0, cudaChannelFormatKindFloat);
				{ APD_REGION("up.alloc"); MallocArrayMeasured(scene, &cached.array, channelDesc, width, height); }
				cached.width = width;
				cached.height = height;
				cached.version = -1;
			}
			if (cached.version != scene.depth_versions[view]) {
				{ APD_REGION("up.copy"); CUDA_SAFE_CALL(cudaMemcpy2DToArray(cached.array, 0, 0, depths[i].ptr<float>(), depths[i].step[0], width * sizeof(float), height, cudaMemcpyHostToDevice)); }
				cached.version = scene.depth_versions[view];
			}
			cuDepthArray[i] = cached.array;
			struct cudaResourceDesc resDesc;
			memset(&resDesc, 0, sizeof(cudaResourceDesc));
			resDesc.resType = cudaResourceTypeArray;
			resDesc.res.array.array = cuDepthArray[i];
			struct cudaTextureDesc texDesc;
			memset(&texDesc, 0, sizeof(cudaTextureDesc));
			texDesc.addressMode[0] = cudaAddressModeWrap;
			texDesc.addressMode[1] = cudaAddressModeWrap;
			texDesc.filterMode = cudaFilterModePoint;  // depths: fetched only at texel centres, (int)x + 0.5
			texDesc.readMode = cudaReadModeElementType;
			texDesc.normalizedCoords = 0;
			{ APD_REGION("up.texobj"); CUDA_SAFE_CALL(cudaCreateTextureObject(&(texture_depths_host.images[i]), &resDesc, &texDesc, NULL)); }
		}
		{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)&texture_depths_cuda, sizeof(cudaTextureObjects))); }
		{ APD_REGION("up.copy"); CUDA_SAFE_CALL(cudaMemcpy(texture_depths_cuda, &texture_depths_host, sizeof(cudaTextureObjects), cudaMemcpyHostToDevice)); }
	}
	APD_REGION_END(region_depths);
	// =================================================
	APD_REGION_BEGIN(region_buffers, "up.buffers");
	// move camera to gpu
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)&cameras_cuda, sizeof(Camera) * (num_images))); }
	{ APD_REGION("up.copy"); CUDA_SAFE_CALL(cudaMemcpy(cameras_cuda, &cameras[0], sizeof(Camera) * (num_images), cudaMemcpyHostToDevice)); }
	// malloc memory for important data structure
	const int length = width * height;
	// define cost
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)&costs_cuda, sizeof(float) * length)); }
	// malloc memory for rand states
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)&rand_states_cuda, sizeof(curandState) * length)); }
	// malloc for selected_views
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)&selected_views_cuda, sizeof(unsigned int) * length)); }
	{ APD_REGION("up.copy"); CUDA_SAFE_CALL(cudaMemcpy(selected_views_cuda, selected_views_host.ptr<unsigned int>(0), sizeof(unsigned int) * length, cudaMemcpyHostToDevice)); }
	// view weight
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)&view_weight_cuda, sizeof(uchar) * length * MAX_IMAGES)); }
	// move plane hypotheses to gpu
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)&plane_hypotheses_cuda, sizeof(float4) * length)); }
	{ APD_REGION("up.copy"); CUDA_SAFE_CALL(cudaMemcpy(plane_hypotheses_cuda, plane_hypotheses_host, sizeof(float4) * length, cudaMemcpyHostToDevice)); }
	// malloc memory for fit plane 
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)&fit_plane_hypotheses_cuda, sizeof(float4) * length)); }
	{ APD_REGION("up.memset"); CUDA_SAFE_CALL(cudaMemset(fit_plane_hypotheses_cuda, 0, sizeof(float4) * length)); }
	// malloc memory for weak info
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void **)(&weak_info_cuda), length * sizeof(uchar))); }
	{ APD_REGION("up.copy"); CUDA_SAFE_CALL(cudaMemcpy(weak_info_cuda, weak_info_host.ptr<uchar>(0), length * sizeof(uchar), cudaMemcpyHostToDevice)); }
	// malloc memory for weak reliable info
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void **)(&weak_reliable_cuda), length * sizeof(uchar))); }
	// malloc memory for nearest strong points
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)(&weak_nearest_strong), length * sizeof(short2))); }
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)(&column_nearest_strong), length * sizeof(signed char))); }
	// move neighbour map to gpu
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)(&neigbours_map_cuda), length * sizeof(int))); }
	// without APD (round 0) the map is never filled and stays empty: APD-MVS's copy from its null
	// data failed (invalid argument, unchecked) and left the buffer as allocated, so it is skipped
	{ APD_REGION("up.copy"); if (!neighbours_map_host.empty()) CUDA_SAFE_CALL(cudaMemcpy(neigbours_map_cuda, neighbours_map_host.ptr<int>(0), length * sizeof(int), cudaMemcpyHostToDevice)); }
	// malloc memory for deformable ncc
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void **)(&neighbours_cuda), weak_count * NEIGHBOUR_NUM * sizeof(short2))); }
	// move param to gpu
	{ APD_REGION("up.alloc"); CUDA_SAFE_CALL(cudaMalloc((void**)(&params_cuda), sizeof(PatchMatchParams))); }
	{ APD_REGION("up.copy"); CUDA_SAFE_CALL(cudaMemcpy(params_cuda, &params_host, sizeof(PatchMatchParams), cudaMemcpyHostToDevice)); }
	APD_REGION_END(region_buffers);
	// =================================================
#ifdef DEBUG_COST_LINE
	CUDA_SAFE_CALL(cudaMalloc((void**)(&weak_ncc_cost_cuda), sizeof(float) * width * height * 61));
#endif // DEBUG_COST_LINE
}

void APD::SetDataPassHelperInCuda() {
	APD_REGION("up.helper");
	helper_host.width = this->width;
	helper_host.height = this->height;
	helper_host.ref_index = this->problem.ref_image_id;
	helper_host.texture_depths_cuda = this->texture_depths_cuda;
	helper_host.texture_objects_cuda = this->texture_objects_cuda;
	helper_host.cameras_cuda = this->cameras_cuda;
	helper_host.costs_cuda = this->costs_cuda;
	helper_host.neighbours_cuda = this->neighbours_cuda;
	helper_host.neighbours_map_cuda = this->neigbours_map_cuda;
	helper_host.plane_hypotheses_cuda = this->plane_hypotheses_cuda;
	helper_host.rand_states_cuda = this->rand_states_cuda;
	helper_host.selected_views_cuda = this->selected_views_cuda;
	helper_host.weak_info_cuda = this->weak_info_cuda;
	helper_host.params = params_cuda;
	helper_host.debug_point = make_int2(DEBUG_POINT_X, DEBUG_POINT_Y);
	helper_host.show_ncc_info = false;
	helper_host.fit_plane_hypotheses_cuda = fit_plane_hypotheses_cuda;
	helper_host.weak_reliable_cuda = weak_reliable_cuda;
	helper_host.view_weight_cuda = view_weight_cuda;
	helper_host.weak_nearest_strong = weak_nearest_strong;
	helper_host.column_nearest_strong = column_nearest_strong;
#ifdef DEBUG_COST_LINE
	helper_host.weak_ncc_cost_cuda = weak_ncc_cost_cuda;
#endif // DEBUG_COST_LINE
	CUDA_SAFE_CALL(cudaMalloc((void**)(&helper_cuda), sizeof(DataPassHelper)));
	CUDA_SAFE_CALL(cudaMemcpy(helper_cuda, &helper_host, sizeof(DataPassHelper), cudaMemcpyHostToDevice));
}

void Scene::ReleaseImageArrays()
{
	for (auto &array : image_arrays) {
		if (array != nullptr) {
			cudaFreeArray(array);
		}
	}
	image_arrays.clear();
	image_arrays_scale = 0;
}

void Scene::ReleaseDeviceCache()
{
	ReleaseImageArrays();
	for (auto &cached : depth_arrays) {
		if (cached.array != nullptr) {
			cudaFreeArray(cached.array);
		}
	}
	depth_arrays.clear();
	if (work_planes != nullptr) {
		cudaFreeHost(work_planes);
		work_planes = nullptr;
		work_planes_count = 0;
	}
}

float4 APD::GetPlaneHypothesis(int r, int c) {
	return plane_hypotheses_host[c + r * width];
}

cv::Mat APD::GetPixelStates() {
	return weak_info_host;
}

cv::Mat APD::GetSelectedViews() {
	return selected_views_host;
}

int APD::GetWidth() {
	return width;
}

int APD::GetHeight() {
	return height;
}

float APD::GetDepthMin() {
	return params_host.depth_min;
}

float APD::GetDepthMax() {
	return params_host.depth_max;
}

// ---- input hashes (analysis only) ----
static unsigned long long HashBytes(const unsigned char *p, size_t n, unsigned long long h)
{
	const unsigned long long k = 0x9E3779B97F4A7C15ULL;
	size_t i = 0;
	for (; i + 8 <= n; i += 8) {
		unsigned long long w;
		memcpy(&w, p + i, 8);
		h = (h ^ w) * k;
		h ^= h >> 29;
	}
	for (; i < n; ++i) {
		h = (h ^ p[i]) * k;
		h ^= h >> 29;
	}
	return h;
}

bool InputHashEnabled()
{
	static const bool on = [] {
		const char *value = getenv("APD_HASH_INPUTS");
		return value && *value && *value != '0';
	}();
	return on;
}

// Row by row over the visible width, so padding between rows is not hashed.
void APD::HashInputs()
{
	const std::string tag = StringPrintf("INHASH scale=%d img=%d iter=%d state=%d", problem.scale_size, problem.ref_image_id, problem.iteration, (int)problem.params.state);
	for (int i = 0; i < num_images; ++i) {
		const int view = (i == 0) ? problem.ref_image_id : problem.src_image_ids[i - 1];
		const cv::Mat &image = images[i];
		unsigned long long h = 0xcbf29ce484222325ULL;
		for (int r = 0; r < image.rows; ++r) {
			h = HashBytes(image.ptr<unsigned char>(r), (size_t)image.cols * image.elemSize(), h);
		}
		const unsigned long long hc = HashBytes(reinterpret_cast<const unsigned char *>(&cameras[i]), sizeof(Camera), 0xcbf29ce484222325ULL);
		std::cout << tag << StringPrintf(" slot=%d view=%d type=%d %dx%d image=%016llx camera=%016llx", i, view, image.type(), image.cols, image.rows, h, hc) << std::endl;
	}
	std::cout << tag << StringPrintf(" size=%dx%d num_images=%d", width, height, num_images) << std::endl;
}

void RescaleImageAndCamera(cv::Mat &src, cv::Mat &dst, cv::Mat &depth, Camera &camera)
{
	const int cols = depth.cols;
	const int rows = depth.rows;

	if (cols == src.cols && rows == src.rows) {
		dst = src.clone();
		return;
	}

	const float scale_x = cols / static_cast<float>(src.cols);
	const float scale_y = rows / static_cast<float>(src.rows);

	cv::resize(src, dst, cv::Size(cols, rows), 0, 0, cv::INTER_LINEAR);

	camera.K[0] *= scale_x;
	camera.K[2] *= scale_x;
	camera.K[4] *= scale_y;
	camera.K[5] *= scale_y;
	camera.width = cols;
	camera.height = rows;
}

template <typename TYPE>
void RescaleMatToTargetSize(const cv::Mat &src, cv::Mat &dst, const cv::Size2i &target_size) {
	if (src.cols == target_size.width && src.rows == target_size.height) {
		return;
	}
	const float scale_x = target_size.width / static_cast<float>(src.cols);
	const float scale_y = target_size.height / static_cast<float>(src.rows);

	// src may be the same matrix as dst: this header keeps the source data alive after dst
	// is given new memory, so no copy of it is needed
	const cv::Mat source = src;
	// not zero-filled: the clamp below writes every destination pixel
	cv::Mat out(target_size.height, target_size.width, src.type());

	// output rows are independent, so they are split over OpenCV's thread pool
	cv::parallel_for_(cv::Range(0, target_size.height), [&](const cv::Range &rows) {
		for (int r = rows.start; r < rows.end; ++r) {
			// rows follow the height ratio (scale_y), columns the width ratio (scale_x); the last
			// source row/column is clamped so that every destination pixel is written
			const int o_r = std::min(static_cast<int>(r / scale_y), source.rows - 1);
			const TYPE *source_row = source.ptr<TYPE>(o_r);
			TYPE *out_row = out.ptr<TYPE>(r);
			for (int c = 0; c < target_size.width; ++c) {
				const int o_c = std::min(static_cast<int>(c / scale_x), source.cols - 1);
				out_row[c] = source_row[o_c];
			}
		}
	});
	dst = out;
}

float3 Get3DPointonWorld(const int x, const int y, const float depth, const Camera camera)
{
	float3 pointX;
	float3 tmpX;
	// Reprojection
	pointX.x = depth * (x - camera.K[2]) / camera.K[0];
	pointX.y = depth * (y - camera.K[5]) / camera.K[4];
	pointX.z = depth;

	// Rotation
	tmpX.x = camera.R[0] * pointX.x + camera.R[3] * pointX.y + camera.R[6] * pointX.z;
	tmpX.y = camera.R[1] * pointX.x + camera.R[4] * pointX.y + camera.R[7] * pointX.z;
	tmpX.z = camera.R[2] * pointX.x + camera.R[5] * pointX.y + camera.R[8] * pointX.z;

	// Transformation
	float3 C;
	C.x = -(camera.R[0] * camera.t[0] + camera.R[3] * camera.t[1] + camera.R[6] * camera.t[2]);
	C.y = -(camera.R[1] * camera.t[0] + camera.R[4] * camera.t[1] + camera.R[7] * camera.t[2]);
	C.z = -(camera.R[2] * camera.t[0] + camera.R[5] * camera.t[1] + camera.R[8] * camera.t[2]);
	pointX.x = tmpX.x + C.x;
	pointX.y = tmpX.y + C.y;
	pointX.z = tmpX.z + C.z;

	return pointX;
}

void ProjectCamera(const float3 PointX, const Camera camera, float2 &point, float &depth)
{
	float3 tmp;
	tmp.x = camera.R[0] * PointX.x + camera.R[1] * PointX.y + camera.R[2] * PointX.z + camera.t[0];
	tmp.y = camera.R[3] * PointX.x + camera.R[4] * PointX.y + camera.R[5] * PointX.z + camera.t[1];
	tmp.z = camera.R[6] * PointX.x + camera.R[7] * PointX.y + camera.R[8] * PointX.z + camera.t[2];

	depth = camera.K[6] * tmp.x + camera.K[7] * tmp.y + camera.K[8] * tmp.z;
	point.x = (camera.K[0] * tmp.x + camera.K[1] * tmp.y + camera.K[2] * tmp.z) / depth;
	point.y = (camera.K[3] * tmp.x + camera.K[4] * tmp.y + camera.K[5] * tmp.z) / depth;
}

float GetAngle(const cv::Vec3f &v1, const cv::Vec3f &v2)
{
	float dot_product = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2];
	float angle = acosf(dot_product);
	//if angle is not a number the dot product was 1 and thus the two vectors should be identical --> return 0
	if (angle != angle)
		return 0.0f;

	return angle;
}

// ETH version
void RunFusion(const std::vector<Problem> &problems, std::vector<PointList> &PointCloud)
{
	int num_images = problems.size();

	std::vector<cv::Mat> images;
	std::vector<Camera> cameras;
	std::vector<cv::Mat> depths;
	std::vector<cv::Mat> normals;
	std::vector<cv::Mat> masks;
	std::vector<cv::Mat> weaks;
	images.clear();
	cameras.clear();
	depths.clear();
	normals.clear();
	masks.clear();
	weaks.clear();
	std::unordered_map<int, int> imageIdToindexMap;

	{
		BENCH_PHASE("fusion.load");
		for (int i = 0; i < num_images; ++i) {
			const auto &problem = problems[i];
			std::cout << "Reading image " << std::setw(8) << std::setfill('0') << i << "..." << std::endl;
			imageIdToindexMap.emplace(problem.ref_image_id, i);
			cv::Mat image = problem.scene->color_images[problem.ref_image_id];
			Camera camera = problem.scene->cameras[problem.ref_image_id];
	
			cv::Mat depth = problem.scene->depths[problem.ref_image_id];
			cv::Mat normal = problem.scene->normals[problem.ref_image_id];
			cv::Mat weak = problem.scene->weaks[problem.ref_image_id];
	
			cv::Mat scaled_image;
			RescaleImageAndCamera(image, scaled_image, depth, camera);
			images.emplace_back(scaled_image);
			cameras.emplace_back(camera);
			depths.emplace_back(depth);
			normals.emplace_back(normal);
			cv::Mat mask = cv::Mat::zeros(depth.rows, depth.cols, CV_8UC1);
			masks.emplace_back(mask);
			RescaleMatToTargetSize<uchar>(weak, weak, cv::Size2i(depth.cols, depth.rows));
			weaks.emplace_back(weak);
		}
	}
	PointCloud.clear();

	{
		BENCH_PHASE("fusion.consistency");
		for (int i = 0; i < num_images; ++i) {
			std::cout << "Fusing image " << std::setw(8) << std::setfill('0') << i << "..." << std::endl;
			const auto &problem = problems[i];
			int ref_index = imageIdToindexMap[problem.ref_image_id];
			const int cols = depths[ref_index].cols;
			const int rows = depths[ref_index].rows;
			int num_ngb = problem.src_image_ids.size();
			for (int r = 0; r < rows; ++r) {
				for (int c = 0; c < cols; ++c) {
					if (masks[ref_index].at<uchar>(r, c) == 1) {
						continue;
					}

					float ref_depth = depths[ref_index].at<float>(r, c);
					if (ref_depth <= 0.0)
						continue;
					const cv::Vec3f ref_normal = normals[ref_index].at<cv::Vec3f>(r, c);
					float3 PointX = Get3DPointonWorld(c, r, ref_depth, cameras[ref_index]);
					float3 consistent_Point = PointX;
					int num_consistent = 0;
					float dynamic_consistency = 0.0f;
					std::vector<int2> used_list(num_ngb, make_int2(-1, -1));
					for (int j = 0; j < num_ngb; ++j) {
						int src_index = imageIdToindexMap[problem.src_image_ids[j]];
						const int src_cols = depths[src_index].cols;
						const int src_rows = depths[src_index].rows;
						float2 point;
						float proj_depth;
						ProjectCamera(PointX, cameras[src_index], point, proj_depth);
						int src_r = int(point.y + 0.5f);
						int src_c = int(point.x + 0.5f);
						if (src_c >= 0 && src_c < src_cols && src_r >= 0 && src_r < src_rows) {
							if (masks[src_index].at<uchar>(src_r, src_c) == 1)
								continue;
							float src_depth = depths[src_index].at<float>(src_r, src_c);
							if (src_depth <= 0.0)
								continue;
							const cv::Vec3f src_normal = normals[src_index].at<cv::Vec3f>(src_r, src_c);
							float3 tmp_X = Get3DPointonWorld(src_c, src_r, src_depth, cameras[src_index]);
							float2 tmp_pt;
							ProjectCamera(tmp_X, cameras[ref_index], tmp_pt, proj_depth);
							float reproj_error = sqrt(pow(c - tmp_pt.x, 2) + pow(r - tmp_pt.y, 2));
							float relative_depth_diff = fabs(proj_depth - ref_depth) / ref_depth;
							float angle = GetAngle(ref_normal, src_normal);

							if (reproj_error < 2.0f && relative_depth_diff < 0.01f && angle < 0.174533f) {
								used_list[j].x = src_c;
								used_list[j].y = src_r;
								float tmp_index = reproj_error + 200 * relative_depth_diff + angle * 10;
								dynamic_consistency += exp(-tmp_index);
								num_consistent++;
							}
						}
					}
					float factor = (weaks[ref_index].at<uchar>(r, c) == WEAK ? 0.45f : 0.3f);
					if (num_consistent >= 1 && (dynamic_consistency > factor * num_consistent)) {
						PointList point3D;
						point3D.coord = consistent_Point;
						float consistent_Color[3] = { (float)images[ref_index].at<cv::Vec3b>(r, c)[0], (float)images[ref_index].at<cv::Vec3b>(r, c)[1], (float)images[ref_index].at<cv::Vec3b>(r, c)[2] };
						for (int j = 0; j < num_ngb; ++j) {
							if (used_list[j].x == -1)
								continue;
							int src_index = imageIdToindexMap[problem.src_image_ids[j]];
							masks[src_index].at<uchar>(used_list[j].y, used_list[j].x) = 1;
							const auto &color = images[src_index].at<cv::Vec3b>(used_list[j].y, used_list[j].x);
							consistent_Color[0] += color[0];
							consistent_Color[1] += color[1];
							consistent_Color[2] += color[2];
						}
						consistent_Color[0] /= (num_consistent + 1);
						consistent_Color[1] /= (num_consistent + 1);
						consistent_Color[2] /= (num_consistent + 1);
						point3D.color = make_float3(consistent_Color[0], consistent_Color[1], consistent_Color[2]);
						PointCloud.emplace_back(point3D);
					}

				}
			}
		}
	}
}

void RunFusion_TAT_Intermediate(const std::filesystem::path &dense_folder, const std::vector<Problem> &problems)
{
	int num_images = problems.size();
	std::filesystem::path image_folder = dense_folder / "images";
	std::filesystem::path cam_folder = dense_folder / "cams";
	const float dist_base = 0.25f;
	const float depth_base = 1.0f / 3500.0f;

	const float angle_base = 0.06981317007977318f; // 4 degree
	const float angle_grad = 0.05235987755982988f; // 3 degree

	std::vector<cv::Mat> images;
	std::vector<Camera> cameras;
	std::vector<cv::Mat> depths;
	std::vector<cv::Mat> normals;
	std::vector<cv::Mat> masks;
	std::vector<cv::Mat> blocks;
	images.clear();
	cameras.clear();
	depths.clear();
	normals.clear();
	masks.clear();
	blocks.clear();
	std::unordered_map<int, int> imageIdToindexMap;

	std::filesystem::path block_folder = dense_folder / "blocks";
	bool use_block = false;
	if (exists(block_folder)) {
		use_block = true;
	}

	for (int i = 0; i < num_images; ++i) {
		const auto &problem = problems[i];
		std::cout << "Reading image " << std::setw(8) << std::setfill('0') << i << "..." << std::endl;
		std::filesystem::path image_path = image_folder / (ToFormatIndex(problem.ref_image_id) + ".jpg");
		imageIdToindexMap.emplace(problem.ref_image_id, i);
		cv::Mat image = cv::imread(image_path.string(), cv::IMREAD_COLOR);
		std::filesystem::path cam_path = cam_folder / (ToFormatIndex(problem.ref_image_id) + "_cam.txt");
		Camera camera;
		ReadCamera(cam_path, camera);

		std::filesystem::path depth_path = problem.result_folder / "depths.dmb";
		std::filesystem::path normal_path = problem.result_folder / "normals.dmb";
		cv::Mat depth, normal;
		ReadBinMat(depth_path, depth);
		ReadBinMat(normal_path, normal);

		if (use_block) {
			std::filesystem::path block_path = block_folder / ("mask_" + std::to_string(problem.ref_image_id) + ".jpg");
			cv::Mat block_jpg = cv::imread(block_path.string(), cv::IMREAD_GRAYSCALE);
			blocks.emplace_back(block_jpg);
		}

		cv::Mat scaled_image;
		RescaleImageAndCamera(image, scaled_image, depth, camera);
		images.emplace_back(scaled_image);
		cameras.emplace_back(camera);
		depths.emplace_back(depth);
		normals.emplace_back(normal);
		cv::Mat mask = cv::Mat::zeros(depth.rows, depth.cols, CV_8UC1);
		masks.emplace_back(mask);
	}

	std::vector<PointList> PointCloud;
	PointCloud.clear();

	struct CostData
	{
		float dist;
		float depth;
		float angle;
		int src_r;
		int src_c;
		bool use;

		CostData () {
			dist = FLT_MAX;
			depth = FLT_MAX;
			angle = FLT_MAX;
		}
	};
	

	for (int i = 0; i < num_images; ++i) {
		std::cout << "Fusing image " << std::setw(8) << std::setfill('0') << i << "..." << std::endl;
		const auto &problem = problems[i];
		int ref_index = imageIdToindexMap[problem.ref_image_id];
		const int cols = depths[ref_index].cols;
		const int rows = depths[ref_index].rows;
		int num_ngb = problem.src_image_ids.size();
		std::vector<CostData> diff(num_ngb, CostData());
		for (int r = 0; r < rows; ++r) {
			for (int c = 0; c < cols; ++c) {
				if (use_block && blocks[ref_index].at<uchar>(r, c) < 128) {
					continue;
				}

				float ref_depth = depths[ref_index].at<float>(r, c);
				if (ref_depth <= 0.0)
					continue;
				const cv::Vec3f ref_normal = normals[ref_index].at<cv::Vec3f>(r, c);
				float3 PointX = Get3DPointonWorld(c, r, ref_depth, cameras[ref_index]);
				float3 consistent_Point = PointX;
				for (int j = 0; j < num_ngb; ++j) {
					int src_index = imageIdToindexMap[problem.src_image_ids[j]];
					const int src_cols = depths[src_index].cols;
					const int src_rows = depths[src_index].rows;
					float2 point;
					float proj_depth;
					ProjectCamera(PointX, cameras[src_index], point, proj_depth);
					int src_r = int(point.y + 0.5f);
					int src_c = int(point.x + 0.5f);
					if (src_c >= 0 && src_c < src_cols && src_r >= 0 && src_r < src_rows) {
						if (masks[src_index].at<uchar>(src_r, src_c) == 1)
							continue;
						float src_depth = depths[src_index].at<float>(src_r, src_c);
						if (src_depth <= 0.0)
							continue;
						const cv::Vec3f src_normal = normals[src_index].at<cv::Vec3f>(src_r, src_c);
						float3 tmp_X = Get3DPointonWorld(src_c, src_r, src_depth, cameras[src_index]);
						float2 tmp_pt;
						ProjectCamera(tmp_X, cameras[ref_index], tmp_pt, proj_depth);
						float reproj_error = sqrt(pow(c - tmp_pt.x, 2) + pow(r - tmp_pt.y, 2));
						float relative_depth_diff = fabs(proj_depth - ref_depth) / ref_depth;
						float angle = GetAngle(ref_normal, src_normal);
						diff[j].dist = reproj_error;
						diff[j].depth = relative_depth_diff;
						diff[j].angle = angle;
						diff[j].src_r = src_r;
						diff[j].src_c = src_c;
					}
				}
				for (int k = 2; k <= num_ngb; ++k) {
					int count = 0;
					for (int j = 0; j < num_ngb; ++j) {
						diff[j].use = false;
						if (diff[j].dist < k * dist_base && diff[j].depth < k * depth_base && diff[j].angle < (k * angle_grad + angle_base)) {
							count++;
							diff[j].use = true;
						}
					}
					if (count >= k) {
						PointList point3D;						
						float consistent_Color[3] = { (float)images[ref_index].at<cv::Vec3b>(r, c)[0], (float)images[ref_index].at<cv::Vec3b>(r, c)[1], (float)images[ref_index].at<cv::Vec3b>(r, c)[2] };
						for (int j = 0; j < num_ngb; ++j) {
							if (diff[j].use) {
								int src_index = imageIdToindexMap[problem.src_image_ids[j]];
								consistent_Color[0] += (float)images[src_index].at<cv::Vec3b>(diff[j].src_r, diff[j].src_c)[0];
								consistent_Color[1] += (float)images[src_index].at<cv::Vec3b>(diff[j].src_r, diff[j].src_c)[1];
								consistent_Color[2] += (float)images[src_index].at<cv::Vec3b>(diff[j].src_r, diff[j].src_c)[2];
							}
						}
						consistent_Color[0] /= (count + 1.0f);
						consistent_Color[1] /= (count + 1.0f);
						consistent_Color[2] /= (count + 1.0f);

						point3D.coord = consistent_Point;
						point3D.color = make_float3(consistent_Color[0], consistent_Color[1], consistent_Color[2]);
						PointCloud.emplace_back(point3D);
						masks[ref_index].at<uchar>(r, c) = 1;
						break;
					}
				}
			}
		}
	}
	std::filesystem::path ply_path = dense_folder / "APD" / "APD.ply";
	ExportPointCloud(ply_path, PointCloud);
}

void RunFusion_TAT_advanced(const std::filesystem::path &dense_folder, const std::vector<Problem> &problems)
{
	int num_images = problems.size();
	std::filesystem::path image_folder = dense_folder / "images";
	std::filesystem::path cam_folder = dense_folder / "cams";
	const float dist_base = 0.25f;
	const float depth_base = 1.0f / 3000.0f;

	std::vector<cv::Mat> images;
	std::vector<Camera> cameras;
	std::vector<cv::Mat> depths;
	std::vector<cv::Mat> normals;
	std::vector<cv::Mat> masks;
	std::vector<cv::Mat> blocks;
	images.clear();
	cameras.clear();
	depths.clear();
	normals.clear();
	masks.clear();
	blocks.clear();
	std::unordered_map<int, int> imageIdToindexMap;

	std::filesystem::path block_folder = dense_folder / "blocks";
	bool use_block = false;
	if (exists(block_folder)) {
		use_block = true;
	}

	for (int i = 0; i < num_images; ++i) {
		const auto &problem = problems[i];
		std::cout << "Reading image " << std::setw(8) << std::setfill('0') << i << "..." << std::endl;
		std::filesystem::path image_path = image_folder / (ToFormatIndex(problem.ref_image_id) + ".jpg");
		imageIdToindexMap.emplace(problem.ref_image_id, i);
		cv::Mat image = cv::imread(image_path.string(), cv::IMREAD_COLOR);
		std::filesystem::path cam_path = cam_folder / (ToFormatIndex(problem.ref_image_id) + "_cam.txt");
		Camera camera;
		ReadCamera(cam_path, camera);

		std::filesystem::path depth_path = problem.result_folder / "depths.dmb";
		std::filesystem::path normal_path = problem.result_folder / "normals.dmb";
		cv::Mat depth, normal;
		ReadBinMat(depth_path, depth);
		ReadBinMat(normal_path, normal);

		if (use_block) {
			std::filesystem::path block_path = block_folder / ("mask_" + std::to_string(problem.ref_image_id) + ".jpg");
			cv::Mat block_jpg = cv::imread(block_path.string(), cv::IMREAD_GRAYSCALE);
			blocks.emplace_back(block_jpg);
		}

		cv::Mat scaled_image;
		RescaleImageAndCamera(image, scaled_image, depth, camera);
		images.emplace_back(scaled_image);
		cameras.emplace_back(camera);
		depths.emplace_back(depth);
		normals.emplace_back(normal);
		cv::Mat mask = cv::Mat::zeros(depth.rows, depth.cols, CV_8UC1);
		masks.emplace_back(mask);
	}

	std::vector<PointList> PointCloud;
	PointCloud.clear();

	struct CostData
	{
		float dist;
		float depth;
		float angle;

		CostData () {
			dist = FLT_MAX;
			depth = FLT_MAX;
			angle = FLT_MAX;
		}
	};
	

	for (int i = 0; i < num_images; ++i) {
		std::cout << "Fusing image " << std::setw(8) << std::setfill('0') << i << "..." << std::endl;
		const auto &problem = problems[i];
		int ref_index = imageIdToindexMap[problem.ref_image_id];
		const int cols = depths[ref_index].cols;
		const int rows = depths[ref_index].rows;
		int num_ngb = problem.src_image_ids.size();
		std::vector<CostData> diff(num_ngb, CostData());
		for (int r = 0; r < rows; ++r) {
			for (int c = 0; c < cols; ++c) {
				if (use_block && blocks[ref_index].at<uchar>(r, c) < 128) {
					continue;
				}

				float ref_depth = depths[ref_index].at<float>(r, c);
				if (ref_depth <= 0.0)
					continue;
				const cv::Vec3f ref_normal = normals[ref_index].at<cv::Vec3f>(r, c);
				float3 PointX = Get3DPointonWorld(c, r, ref_depth, cameras[ref_index]);
				float3 consistent_Point = PointX;
				float consistent_Color[3] = { (float)images[ref_index].at<cv::Vec3b>(r, c)[0], (float)images[ref_index].at<cv::Vec3b>(r, c)[1], (float)images[ref_index].at<cv::Vec3b>(r, c)[2] };

				for (int j = 0; j < num_ngb; ++j) {
					int src_index = imageIdToindexMap[problem.src_image_ids[j]];
					const int src_cols = depths[src_index].cols;
					const int src_rows = depths[src_index].rows;
					float2 point;
					float proj_depth;
					ProjectCamera(PointX, cameras[src_index], point, proj_depth);
					int src_r = int(point.y + 0.5f);
					int src_c = int(point.x + 0.5f);
					if (src_c >= 0 && src_c < src_cols && src_r >= 0 && src_r < src_rows) {
						if (masks[src_index].at<uchar>(src_r, src_c) == 1)
							continue;
						float src_depth = depths[src_index].at<float>(src_r, src_c);
						if (src_depth <= 0.0)
							continue;
						const cv::Vec3f src_normal = normals[src_index].at<cv::Vec3f>(src_r, src_c);
						float3 tmp_X = Get3DPointonWorld(src_c, src_r, src_depth, cameras[src_index]);
						float2 tmp_pt;
						ProjectCamera(tmp_X, cameras[ref_index], tmp_pt, proj_depth);
						float reproj_error = sqrt(pow(c - tmp_pt.x, 2) + pow(r - tmp_pt.y, 2));
						float relative_depth_diff = fabs(proj_depth - ref_depth) / ref_depth;
						float angle = GetAngle(ref_normal, src_normal);
						diff[j].dist = reproj_error;
						diff[j].depth = relative_depth_diff;
						diff[j].angle = angle;
					}
				}
				for (int k = 2; k <= num_ngb; ++k) {
					int count = 0;
					for (int j = 0; j < num_ngb; ++j) {
						if (diff[j].dist < k * dist_base && diff[j].depth < k * depth_base) {
							count++;
						}
					}
					if (count >= k) {
						PointList point3D;
						point3D.coord = consistent_Point;
						point3D.color = make_float3(consistent_Color[0], consistent_Color[1], consistent_Color[2]);
						PointCloud.emplace_back(point3D);
						masks[ref_index].at<uchar>(r, c) = 1;
						break;
					}
				}
			}
		}
	}
	std::filesystem::path ply_path = dense_folder / "APD" / "APD.ply";
	ExportPointCloud(ply_path, PointCloud);
}

} // namespace apd
