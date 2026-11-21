// Origin: APD-MVS, Zeng et al., "Adaptive Patch Deformation for Textureless-Resilient
// Multi-View Stereo" (CVPR 2023), https://github.com/whoiszzj/APD-MVS. MIT License,
// Copyright (c) 2023 Zhaojie Zeng; see LICENSE in this directory. Imported at commit
// b105b0b of https://github.com/gaborpelesz/APD-MVS (upstream 95be7c9); every change
// since is in this repository's history.

#ifndef _APD_H_
#define _APD_H_
#include "main.h"

#include <cuda_runtime.h>
#include <curand_kernel.h>

namespace apd {

// Every CUDA call whose failure would otherwise go unnoticed. An allocation failure prints
// "CUDA error: out of memory" with the failed call, so that a device out-of-memory is reported
// as such (and not as a later illegal address, or a silent texture of zeros).
#define CUDA_SAFE_CALL(call) CudaSafeCall((call), #call, __FILE__, __LINE__)
#define CUDA_CHECK_ERROR() CudaCheckError(__FILE__, __LINE__)
#define M_PI 3.14159265358979323846

void CudaSafeCall(const cudaError_t error, const char* call, const std::string& file, const int line);

void CudaCheckError(const char* file, const int line);

bool ReadBinMat(const std::filesystem::path &mat_path, cv::Mat &mat);

bool WriteBinMat(const std::filesystem::path &mat_path, const cv::Mat &mat);

bool ReadCamera(const std::filesystem::path &cam_path, Camera &cam);

bool ShowDepthMap(const std::filesystem::path &depth_path, const cv::Mat& depth, float depth_min, float depth_max);

bool ShowNormalMap(const std::filesystem::path &normal_path, const cv::Mat &normal);

bool ShowWeakImage(const std::filesystem::path &weak_path, const cv::Mat &weak);

bool ExportPointCloud(const std::filesystem::path& point_cloud_path, std::vector<PointList>& pointcloud);

std::string ToFormatIndex(int index);

template <typename TYPE>
void RescaleMatToTargetSize(const cv::Mat &src, cv::Mat &dst, const cv::Size2i &target_size);

void RunFusion(const std::vector<Problem> &problems, std::vector<PointList> &PointCloud);

struct cudaTextureObjects {
	cudaTextureObject_t images[MAX_IMAGES];
};

struct DataPassHelper {
	int width;
	int height;
	int ref_index;
	cudaTextureObjects *texture_objects_cuda;
	cudaTextureObjects *texture_depths_cuda;
	Camera *cameras_cuda;
	float4 *plane_hypotheses_cuda;
	curandState *rand_states_cuda;
	unsigned int *selected_views_cuda;
	short2 *neighbours_cuda;
	int *neighbours_map_cuda;
	uchar *weak_info_cuda;
	float *costs_cuda;
	PatchMatchParams *params;
	int2 debug_point;
	bool show_ncc_info;
	float4* fit_plane_hypotheses_cuda;
	uchar* weak_reliable_cuda;
	uchar *view_weight_cuda;
	short2 *weak_nearest_strong;
	signed char *column_nearest_strong;
#ifdef DEBUG_COST_LINE
	float *weak_ncc_cost_cuda;
#endif // DEBUG_COST_LINE

};

class APD {
public:
	APD(const Problem &problem);
	~APD();

	void InputInitialization();
	void CudaSpaceInitialization();
	void SetDataPassHelperInCuda();
	void RunPatchMatch();
	float4 GetPlaneHypothesis(int r, int c);
	cv::Mat GetPixelStates();
	cv::Mat GetSelectedViews();
	int GetWidth();
	int GetHeight();
	float GetDepthMin();
	float GetDepthMax();
	// Analysis only (APD_HASH_INPUTS=1): prints a hash of every image and camera
	// this pass uploads, one INHASH line each. Reads only.
	void HashInputs();
private:
	// The image textures are 8-bit at native scale (scale_size 1), where the images are the
	// original 8-bit grey values; resized scales keep float textures.
	bool ImagesAreU8() const { return problem.scale_size == 1; }
	// Frees device copies of views outside this pass when the device cannot otherwise hold
	// this pass's missing copies and buffers (CudaSpaceInitialization).
	void MakeDeviceRoom(bool images_u8);
	void GenerateWeakFromImage();

	int num_images;
	int width;
	int height;
	Problem problem;
	// =========================
	// image host and cuda
	std::vector<cv::Mat> images;
	cudaTextureObjects texture_objects_host;
	cudaArray *cuArray[MAX_IMAGES];
	cudaTextureObjects *texture_objects_cuda;
	// =========================
	// depth host and cuda
	std::vector<cv::Mat> depths;
	cudaTextureObjects texture_depths_host;
	cudaArray *cuDepthArray[MAX_IMAGES];
	cudaTextureObjects *texture_depths_cuda;
	// =========================
	// camera host and cuda
	std::vector<Camera> cameras;
	Camera *cameras_cuda;
	// =========================
	// weak info host and cuda
	int weak_count;
	cv::Mat weak_info_host;
	uchar *weak_info_cuda;
	uchar *weak_reliable_cuda;
	short2 *weak_nearest_strong;
	// row offset of the nearest reliable pixel in the same column (FindNearestStrongPoint pass 1)
	signed char *column_nearest_strong;
	// =========================
	// neighbour host and cuda
	short2 *neighbours_cuda;
	cv::Mat neighbours_map_host;
	int *neigbours_map_cuda;
	// =========================
	// plane hypotheses host and cuda
	float4 *plane_hypotheses_host;
	float4 *plane_hypotheses_cuda;
	float4 *fit_plane_hypotheses_cuda;
	// =========================
	// cost cuda 
	float *costs_cuda;
	// =========================
	// other var
	// params
	PatchMatchParams params_host;
	PatchMatchParams *params_cuda;
	// random states
	curandState *rand_states_cuda;
	// vis info
	cv::Mat selected_views_host;
	unsigned int *selected_views_cuda;
	// for easy data pass
	DataPassHelper helper_host;
	DataPassHelper *helper_cuda;
	// save view weigth
	uchar *view_weight_cuda;
	//export for test
#ifdef DEBUG_COST_LINE
	float *weak_ncc_cost_cuda;
#endif // DEBUG_COST_LINE
};
// True when APD_HASH_INPUTS is set to something other than "" or "0".
bool InputHashEnabled();
} // namespace apd

#endif // !_APD_H_