// Copyright 2026 kyo
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "rsf_3d_localization/eskf.hpp"

#include <gtest/gtest.h>

using rsf_3d_localization::Eskf;
using rsf_3d_localization::EskfNoise;
using rsf_3d_localization::Pose6;
using rsf_3d_localization::to_pose;
using rsf_3d_localization::to_transform;

TEST(Eskf, StationaryPredictionKeepsPose)
{
  Eskf eskf;
  eskf.reset(to_transform(Pose6{ 1.0, 2.0, 3.0, 0.0, 0.0, 0.5 }), 0.0);
  for (int i = 0; i < 1000; i++)
    eskf.predict(Eigen::Vector3d::Zero(), Eigen::Vector3d(0.0, 0.0, 9.80), 0.005, EskfNoise{});
  Pose6 p = to_pose(eskf.pose());
  EXPECT_NEAR(p.x, 1.0, 1e-6);
  EXPECT_NEAR(p.y, 2.0, 1e-6);
  EXPECT_NEAR(p.z, 3.0, 1e-6);
  EXPECT_NEAR(p.yaw, 0.5, 1e-6);
}

TEST(Eskf, PoseUpdateMovesTowardMeasurement)
{
  Eskf eskf;
  eskf.reset(to_transform(Pose6{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }), 0.0);
  Eigen::Matrix<double, 6, 1> sigma;
  sigma << 0.1, 0.1, 0.1, 0.01, 0.01, 0.01;
  for (int i = 0; i < 20; i++)
    eskf.update_pose(to_transform(Pose6{ 0.5, -0.3, 0.0, 0.0, 0.0, 0.05 }), sigma, 0.0, false);
  Pose6 p = to_pose(eskf.pose());
  EXPECT_NEAR(p.x, 0.5, 0.02);
  EXPECT_NEAR(p.y, -0.3, 0.02);
  EXPECT_NEAR(p.yaw, 0.05, 0.005);
}

TEST(Eskf, GatedPositionIsRejected)
{
  Eskf eskf;
  eskf.reset(to_transform(Pose6{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }), 0.0);
  double nis = eskf.update_position(Eigen::Vector3d(50.0, 0.0, 0.0), Eigen::Vector3d::Zero(), 0.05, 0.1, 30.0, false);
  EXPECT_GT(nis, 30.0);
  EXPECT_NEAR(to_pose(eskf.pose()).x, 0.0, 1e-9);
}

TEST(Eskf, SpeedUpdateSetsVelocity)
{
  Eskf eskf;
  eskf.reset(to_transform(Pose6{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }), 0.0);
  for (int i = 0; i < 50; i++)
    eskf.update_forward_speed(1.0, 0.1, 0.0, false);
  EXPECT_NEAR(eskf.forward_speed(), 1.0, 0.1);
}

TEST(Eskf, GravityUpdateRemovesTiltError)
{
  Eskf eskf;
  eskf.reset(to_transform(Pose6{ 0.0, 0.0, 0.0, 0.0, 0.3, 0.5 }), 0.0);
  for (int i = 0; i < 2000; i++)
  {
    eskf.predict(Eigen::Vector3d::Zero(), Eigen::Vector3d(0.0, 0.0, 9.80), 0.005, EskfNoise{});
    if (i % 20 == 0)
      eskf.update_gravity(Eigen::Vector3d(0.0, 0.0, 9.80), 0.1);
  }
  Pose6 p = to_pose(eskf.pose());
  EXPECT_NEAR(p.pitch, 0.0, 0.02);
  EXPECT_NEAR(p.yaw, 0.5, 1e-3);
}

TEST(Eskf, StationaryUpdatesStopGyroBiasRunaway)
{
  Eskf eskf;
  eskf.reset(to_transform(Pose6{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }), 0.0);
  for (int i = 0; i < 2000; i++)
  {
    Eigen::Vector3d gyro(0.0, i < 600 ? 0.3 : 0.0, 0.0);
    eskf.predict(gyro, Eigen::Vector3d(0.0, 0.0, 9.80), 0.005, EskfNoise{});
    if (i % 20 == 0)
    {
      eskf.update_zero_velocity(0.02);
      eskf.update_gravity(Eigen::Vector3d(0.0, 0.0, 9.80), 0.1);
    }
  }
  Pose6 p = to_pose(eskf.pose());
  EXPECT_NEAR(p.x, 0.0, 0.1);
  EXPECT_NEAR(p.z, 0.0, 0.1);
  EXPECT_NEAR(p.pitch, 0.0, 0.05);
  EXPECT_NEAR(eskf.forward_speed(), 0.0, 0.05);
}

TEST(Eskf, GnssPositionDoesNotRotateHeading)
{
  Eskf eskf;
  eskf.reset(to_transform(Pose6{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.5 }), 0.0);
  Eigen::Vector3d lever(-0.1061, 0.1254, 0.0);
  for (int i = 0; i < 100; i++)
    eskf.update_position(Eigen::Vector3d(0.05, -0.04, 0.0), lever, 0.05, 0.15, 0.0, false);
  EXPECT_NEAR(to_pose(eskf.pose()).yaw, 0.5, 1e-6);
}

TEST(Eskf, ZeroYawRateRemovesGyroBiasDrift)
{
  Eskf eskf;
  eskf.reset(to_transform(Pose6{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 }), 0.0);
  for (int i = 0; i < 28000; i++)
  {
    eskf.predict(Eigen::Vector3d(0.0, 0.0, 0.005), Eigen::Vector3d(0.0, 0.0, 9.80), 0.005, EskfNoise{});
    if (i % 20 == 0)
      eskf.update_zero_yaw_rate(0.005, 0.02);
  }
  EXPECT_NEAR(to_pose(eskf.pose()).yaw, 0.0, 0.1);
}
