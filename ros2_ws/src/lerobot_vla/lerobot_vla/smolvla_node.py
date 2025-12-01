#!/usr/bin/env python3
import torch
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
import numpy as np
import time
from typing import Any

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.utils import hw_to_dataset_features
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.motors import Motor, MotorCalibration, MotorNormMode

MAX_EPISODES = 5
MAX_STEPS_PER_EPISODE = 1000
MODEL_ID = "lerobot/smolvla_base"


class SmolVLANode(Node):
    """SmolVLA Node - Receives camera images and joint states, predicts actions"""
    
    def __init__(self):
        super().__init__('smolvla_node')
        
        # パラメータ
        self.declare_parameter('action_rate', 30.0)  # アクション生成頻度 (Hz)
        
        self.action_rate = self.get_parameter('action_rate').value

        # VLA設定
        self.device = torch.device("mps")
        self.model_id = MODEL_ID
        self.model = SmolVLAPolicy.from_pretrained(self.model_id)
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.model.config,
            self.model_id,
            preprocessor_overrides={"device_processor": {"device": str(self.device)}},
        )
        self.camera_config = {
            "camera1": OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=30),
            "camera2": OpenCVCameraConfig(index_or_path=1, width=640, height=480, fps=30),
            "camera3": OpenCVCameraConfig(index_or_path=2, width=480, height=360, fps=30),
        }
        self.cameras = make_cameras_from_configs(self.camera_config)
        self.task = "move to the middle position"
        self.robot_type = "so101_follower"
        
        norm_mode_body = MotorNormMode.RANGE_M100_100
        self.motors = {
                "shoulder_pan": Motor(1, "sts3215", norm_mode_body),
                "shoulder_lift": Motor(2, "sts3215", norm_mode_body),
                "elbow_flex": Motor(3, "sts3215", norm_mode_body),
                "wrist_flex": Motor(4, "sts3215", norm_mode_body),
                "wrist_roll": Motor(5, "sts3215", norm_mode_body),
                "gripper": Motor(6, "sts3215", MotorNormMode.RANGE_0_100),
            }
        
        motor_hw_features = {f"{motor}.pos": float for motor in self.motors}
        camera_hw_features = {
            cam: (self.camera_config[cam].height, self.camera_config[cam].width, 3)
            for cam in self.cameras
        }
        
        # LeRobot形式に変換
        self.action_features = hw_to_dataset_features(
            motor_hw_features,
            "action",
            use_video=False
        )
        self.obs_features = hw_to_dataset_features(
            {**motor_hw_features, **camera_hw_features},
            "observation",
            use_video=False
        )
        self.dataset_features = {**self.action_features, **self.obs_features}
        
        # モータ特徴名のリストを保存（get_observationで使用）
        self.motor_feature_names = list(motor_hw_features.keys())
        
        # カメラ画像のサブスクライバー
        # MuJoCoシミュレーションのトピック名に合わせる
        self.top_camera_sub = self.create_subscription(
            Image,
            '/top_camera',
            self.top_camera_callback,
            30
        )
        self.side_camera_sub = self.create_subscription(
            Image,
            '/side_camera',
            self.side_camera_callback,
            30
        )
        self.wrist_camera_sub = self.create_subscription(
            Image,
            '/wrist_camera',
            self.wrist_camera_callback,
            30
        )
        
        # ジョイント状態のサブスクライバー
        self.joint_state_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_state_callback,
            30
        )
        
        # アームコントロールのパブリッシャー
        self.arm_pub = self.create_publisher(
            JointTrajectory,
            '/arm_controller/joint_trajectory',
            30
        )
        
        # 状態変数
        self.top_camera_received = False
        self.side_camera_received = False
        self.wrist_camera_received = False
        self.current_joint_positions = np.zeros(5)  # ジョイント1-5
        self.current_gripper_position = 0.0  # ジョイント6（グリッパー）
        self.joint_state_received = False
        
        # カメラ画像の保存（最新のフレーム）
        self.top_camera_image = None
        self.side_camera_image = None
        self.wrist_camera_image = None
        
        # 統計情報
        self.camera_frame_counts = {
            'top': 0,
            'side': 0,
            'wrist': 0
        }
        self.action_count = 0
        
        # エラーログ制御（毎回ログを出さないように）
        self.error_log_counter = 0
        self.error_log_interval = 50  # 50回に1回エラーログを出力
        
        # 動作パターン用の変数
        self.start_time = time.time()
        self.motion_phase = 0.0
        
        # アクション生成タイマー
        timer_period = 1.0 / self.action_rate
        self.action_timer = self.create_timer(timer_period, self.generate_action)
        
        # ステータス表示タイマー（5秒ごと）
        self.status_timer = self.create_timer(5.0, self.print_status)
        
        self.get_logger().info('SmolVLA Node started')
    
    def top_camera_callback(self, msg: Image):
        """Top camera image callback"""
        try:
            cv_image = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            self.top_camera_image = cv_image
            self.top_camera_received = True
            self.camera_frame_counts['top'] += 1
        except Exception as e:
            self.get_logger().error(f'Top camera conversion error: {e}')
    
    def side_camera_callback(self, msg: Image):
        """Side camera image callback"""
        try:
            cv_image = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            self.side_camera_image = cv_image
            self.side_camera_received = True
            self.camera_frame_counts['side'] += 1
        except Exception as e:
            self.get_logger().error(f'Side camera conversion error: {e}')
    
    def wrist_camera_callback(self, msg: Image):
        """Wrist camera image callback"""
        try:
            cv_image = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            self.wrist_camera_image = cv_image
            self.wrist_camera_received = True
            self.camera_frame_counts['wrist'] += 1
        except Exception as e:
            self.get_logger().error(f'Wrist camera conversion error: {e}')
    
    def joint_state_callback(self, msg: JointState):
        """Joint state callback"""
        for i, name in enumerate(msg.name):
            if name in ['1', '2', '3', '4', '5']:
                idx = int(name) - 1
                if i < len(msg.position):
                    self.current_joint_positions[idx] = msg.position[i]
            elif name == '6':  # グリッパー
                if i < len(msg.position):
                    self.current_gripper_position = msg.position[i]
        
        self.joint_state_received = True
    
    def get_observation(self) -> dict[str, Any]:
        """Get observation data (camera images and joint positions)"""
        obs_dict = {}
        
        # モータ値を取得（ジョイント1-5 + グリッパー）
        motor_values = list(self.current_joint_positions.copy())
        motor_values.append(float(self.current_gripper_position))
        
        for feature_name, value in zip(self.motor_feature_names, motor_values):
            obs_dict[feature_name] = float(value)
        
        # カメラ画像を追加（Noneでない場合のみ）
        if self.top_camera_image is not None:
            obs_dict["camera1"] = self.top_camera_image
        if self.side_camera_image is not None:
            obs_dict["camera2"] = self.side_camera_image
        if self.wrist_camera_image is not None:
            obs_dict["camera3"] = self.wrist_camera_image
        
        return obs_dict

    def generate_action(self):
        """Generate action (joint target positions)"""
        # データが取得できているかチェック
        missing_data = []
        if not self.top_camera_received or self.top_camera_image is None:
            missing_data.append('Top Camera')
        if not self.side_camera_received or self.side_camera_image is None:
            missing_data.append('Side Camera')
        if not self.wrist_camera_received or self.wrist_camera_image is None:
            missing_data.append('Wrist Camera')
        if not self.joint_state_received:
            missing_data.append('Joint State')
        
        # データが不足している場合
        if missing_data:
            self.error_log_counter += 1
            # 一定間隔でエラーログを出力
            if self.error_log_counter % self.error_log_interval == 0:
                self.get_logger().error(
                    f'❌ Data not available: {", ".join(missing_data)}\n'
                    f'   Please check the following:\n'
                    f'   1. MuJoCo simulation is running\n'
                    f'   2. Topic names are correct (check with ros2 topic list)\n'
                    f'   3. Cameras are working correctly'
                )
            return
        
        obs = self.get_observation()
        obs_frame = build_inference_frame(
            observation=obs,
            ds_features=self.dataset_features,
            device=self.device,
            task=self.task,
            robot_type=self.robot_type,
        )
        obs = self.preprocess(obs_frame)

        action = self.model.select_action(obs)
        action = self.postprocess(action)
        action = make_robot_action(action, self.dataset_features)
        
        # JointTrajectoryメッセージを作成
        msg = JointTrajectory()
        msg.joint_names = ['1', '2', '3', '4', '5']
        
        point = JointTrajectoryPoint()
        point.positions = [action[f"{motor}.pos"] for motor in self.motors if motor != "gripper"]
        # アクション頻度の2倍の時間で到達（滑らかな動き）
        # 30Hzの場合: 1/30 * 2 = 0.067秒
        time_to_reach = (1.0 / self.action_rate) * 2.0
        point.time_from_start = Duration(
            sec=int(time_to_reach), 
            nanosec=int((time_to_reach % 1) * 1e9)
        )
        
        msg.points = [point]
        
        # パブリッシュ
        self.arm_pub.publish(msg)
        self.action_count += 1
        
        # 最初のアクション送信時に成功メッセージ
        if self.action_count == 1:
            self.get_logger().info('✅ All data is ready. Starting action sending.')
        
        if self.action_count % 10 == 0:
            self.get_logger().info(
                f'Action sending #{self.action_count}: {point.positions}'
            )
    
    def print_status(self):
        """Print status information"""
        self.get_logger().info('=' * 60)
        self.get_logger().info('📊 SmolVLA Node status')
        self.get_logger().info(f'  Camera frame counts:')
        self.get_logger().info(f'    Top:   {self.camera_frame_counts["top"]:6d} frames')
        self.get_logger().info(f'    Side:  {self.camera_frame_counts["side"]:6d} frames')
        self.get_logger().info(f'    Wrist: {self.camera_frame_counts["wrist"]:6d} frames')
        self.get_logger().info(f'  Action count: {self.action_count}')
        self.get_logger().info(f'  Current joint positions: {self.current_joint_positions}')
        self.get_logger().info('=' * 60)


def main(args=None):
    rclpy.init(args=args)
    
    node = None
    try:
        node = SmolVLANode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('\nCtrl+C detected, shutting down...')
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
