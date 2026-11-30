/*
Copyright 2025 Fixstars Corporation

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http ://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Modified 2026 by Gabor Pelesz for CUMVS-APD (APD-MVS's algorithm inside
CUMVS); see the git history for the changes.
*/

#include "io.h"

#include <filesystem>
#include <fstream>
#include <cstring>

#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

namespace cv
{

static double getImageScale(Size imgSize, int maxImageSize)
{
	const int size = std::max(imgSize.width, imgSize.height);
	if (size > maxImageSize)
		return 1. * maxImageSize / size;
	return 1;
}

static Mat scaleImage(const Mat& src, double scale)
{
	Mat dst;
	const int interpolation = scale < 1.0 ? INTER_AREA : INTER_LINEAR;
	resize(src, dst, Size(), scale, scale, interpolation);
	return dst;
}

static Mat scaleCameraParams(const Mat& src, double scale)
{
	Mat dst = src.clone();
	dst(Range(0, 2), Range(0, 3)) *= scale;
	return dst;
}

void makeDirectory(const String& path)
{
	std::filesystem::create_directories(path);
}

void saveImageInfo(const String& filename, const std::vector<String>& imageNames, InputArrayOfArrays _cameraParams)
{
	const int nimages = static_cast<int>(imageNames.size());

	std::vector<Mat> cameraParams;
	_cameraParams.getMatVector(cameraParams);

	FileStorage fs(filename, FileStorage::WRITE);
	fs << "num_images" << nimages;
	fs << "input_images" << "[";
	for (int i = 0; i < nimages; i++)
	{
		fs << "{:";
		fs << "id" << i;
		fs << "filename" << imageNames[i];
		fs << "K" << cameraParams[i].reshape(1, 3);
		fs << "}";
	}
	fs << "]";
}

int loadImageInfo(const String& filename, std::vector<String>& imageNames, std::vector<Mat>& cameraParams)
{
	FileStorage fs(filename, FileStorage::READ);
	CV_Assert(fs.isOpened());

	int nimages = 0;
	fs["num_images"] >> nimages;

	imageNames.clear();
	imageNames.reserve(nimages);

	cameraParams.clear();
	cameraParams.reserve(nimages);

	for (const auto& node : fs["input_images"])
	{
		String imageName;
		Mat K;
		node["filename"] >> imageName;
		node["K"] >> K;
		imageNames.push_back(imageName);
		cameraParams.push_back(K);
	}

	return nimages;
}

void loadImages(const std::vector<String>& filenames, std::vector<Mat>& images, int flags)
{
	const int nimages = static_cast<int>(filenames.size());

	images.resize(nimages);

#pragma omp parallel for
	for (int i = 0; i < nimages; i++)
		images[i] = imread(filenames[i], flags);
}

void loadImagesAndCameras(const String& filenames, std::vector<Mat>& images, std::vector<Mat>& cameras, int maxImageSize)
{
	std::vector<std::string> imageNames;
	const int nimages = loadImageInfo(filenames, imageNames, cameras);

	images.resize(nimages);

#pragma omp parallel for
	for (int i = 0; i < nimages; i++)
	{
		const Mat image = imread(imageNames[i], IMREAD_COLOR);
		const double imageScale = maxImageSize > 0 ? getImageScale(image.size(), maxImageSize) : 0;
		images[i] = imageScale < 1 ? scaleImage(image, imageScale) : image;
		cameras[i] = imageScale < 1 ? scaleCameraParams(cameras[i], imageScale) : cameras[i];
	}
}

void saveGlobalPoses(const String& filename, InputArrayOfArrays _Rs, InputArrayOfArrays _ts)
{
	std::vector<Mat> Rs, ts;
	_Rs.getMatVector(Rs);
	_ts.getMatVector(ts);

	const int nimages = static_cast<int>(Rs.size());

	FileStorage fs(filename, FileStorage::WRITE);
	fs << "num_global_poses" << nimages;
	fs << "global_poses" << "[";
	for (int i = 0; i < nimages; i++)
	{
		fs << "{:";
		fs << "id" << i;
		fs << "R" << Rs[i].reshape(1, 3);
		fs << "t" << ts[i].reshape(1, 3);
		fs << "}";
	}
	fs << "]";
}

void loadGlobalPoses(const String& filename, std::vector<Mat>& Rs, std::vector<Mat>& ts)
{
	FileStorage fs(filename, FileStorage::READ);
	CV_Assert(fs.isOpened());

	int nimages = 0;
	fs["num_global_poses"] >> nimages;

	Rs.clear();
	Rs.reserve(nimages);

	ts.clear();
	ts.reserve(nimages);

	for (const auto& node : fs["global_poses"])
	{
		Mat R;
		Mat t;
		node["R"] >> R;
		node["t"] >> t;
		Rs.push_back(R);
		ts.push_back(t);
	}
}

void saveDepthRanges(const String& filename, InputArray _depthRanges)
{
	const Mat depthRanges = _depthRanges.getMat();
	CV_Assert(depthRanges.type() == CV_32F && depthRanges.cols == 2);

	FileStorage fs(filename, FileStorage::WRITE);
	fs << "num_images" << depthRanges.rows;
	fs << "depth_ranges" << depthRanges;
}

void loadDepthRanges(const String& filename, Mat& depthRanges)
{
	FileStorage fs(filename, FileStorage::READ);
	if (!fs.isOpened())
		CV_Error(Error::StsError, filename + " not found: run app_initialize_ETH3D again (it writes the depth range of each image)");
	fs["depth_ranges"] >> depthRanges;
	CV_Assert(depthRanges.type() == CV_32F && depthRanges.cols == 2);
}

void saveViewIdSets(const String& filename, InputArrayOfArrays _viewIdSets)
{
	std::vector<Mat> viewIdSets;
	_viewIdSets.getMatVector(viewIdSets);

	const int nreferences = static_cast<int>(viewIdSets.size());

	FileStorage fs(filename, FileStorage::WRITE);
	fs << "num_reference_images" << nreferences;
	fs << "view_id_sets" << "[";
	for (int i = 0; i < nreferences; i++)
	{
		const auto& viewIds = viewIdSets[i];

		fs << "{:";
		fs << "id" << viewIds.at<int>(0);
		fs << "view_id_set" << viewIds;
		fs << "}";
	}
	fs << "]";
}

void loadViewIdSets(const String& filename, std::vector<Mat>& viewIdSets)
{
	FileStorage fs(filename, FileStorage::READ);
	CV_Assert(fs.isOpened());

	int nreferences = 0;
	fs["num_reference_images"] >> nreferences;

	viewIdSets.clear();
	viewIdSets.reserve(nreferences);

	for (const auto& node : fs["view_id_sets"])
	{
		Mat viewIds;
		node["view_id_set"] >> viewIds;
		viewIdSets.push_back(viewIds);
	}
}

void writeCloudBinary(const String& filename, InputArray _points, InputArray _colors)
{
	const Mat points = _points.getMat();
	const Mat colors = _colors.getMat();
	const int npoints = points.empty() ? 0 : points.checkVector(3, CV_32F);
	CV_Assert(npoints >= 0 && (npoints == 0 || colors.checkVector(3, CV_8U) == npoints));
	CV_Assert(npoints == 0 || (points.isContinuous() && colors.isContinuous()));

	std::ofstream out(filename, std::ios::binary);
	CV_Assert(out.good());
	out << "ply\n";
	out << "format binary_little_endian 1.0\n";
	out << "element vertex " << npoints << "\n";
	out << "property float x\n";
	out << "property float y\n";
	out << "property float z\n";
	out << "property uchar red\n";
	out << "property uchar green\n";
	out << "property uchar blue\n";
	out << "end_header\n";

	constexpr size_t vertexSize = 3 * sizeof(float) + 3;
	std::vector<char> buffer(vertexSize * npoints);
	const Vec3f* ptrPoints = npoints ? points.ptr<Vec3f>() : nullptr;
	const Vec3b* ptrColors = npoints ? colors.ptr<Vec3b>() : nullptr;
	for (int i = 0; i < npoints; i++)
	{
		char* dst = buffer.data() + vertexSize * i;
		std::memcpy(dst, ptrPoints[i].val, 3 * sizeof(float));
		dst[12] = static_cast<char>(ptrColors[i][2]);
		dst[13] = static_cast<char>(ptrColors[i][1]);
		dst[14] = static_cast<char>(ptrColors[i][0]);
	}
	out.write(buffer.data(), static_cast<std::streamsize>(buffer.size()));
	CV_Assert(out.good());
}

} // namespace cv
