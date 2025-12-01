#!/usr/bin/env python3
import os
import signal
import sys
import numpy as np
from pathlib import Path
import threading
import time

import mujoco
import mujoco.viewer

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.duration import Duration
from sensor_msgs.msg import JointState, Image, CameraInfo
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from control_msgs.action import FollowJointTrajectory
from std_msgs.msg import Header
from builtin_interfaces.msg import Time as TimeMsg


class MuJoCoSimNode(Node):
    """MuJoCo ROS2 simulation node"""
    
    def __init__(self):
        super().__init__('mujoco_sim_node')
        
        # 停止フラグ
        self.shutdown_flag = threading.Event()
        
        # パラメータの宣言
        self.declare_parameter('model_path', '')
        self.declare_parameter('update_rate', 100.0)  # Hz
        self.declare_parameter('render', True)
        self.declare_parameter('camera_width', 640)
        self.declare_parameter('camera_height', 480)
        
        # パラメータの取得
        model_path = self.get_parameter('model_path').value
        self.update_rate = self.get_parameter('update_rate').value
        self.render = self.get_parameter('render').value
        self.camera_width = self.get_parameter('camera_width').value
        self.camera_height = self.get_parameter('camera_height').value
        
        # モデルのロード
        self.get_logger().info(f'Loading model: {model_path}')
        try:
            self.model = mujoco.MjModel.from_xml_path(model_path)
            self.data = mujoco.MjData(self.model)
            
            self.get_logger().info(f'✓ Successfully loaded model')
            
            # シミュレーションのタイムステップを設定（安定性のため）
            self.model.opt.timestep = 0.002  # 2ms（デフォルト）
            # ソルバー反復回数を増やして安定性を向上
            self.model.opt.iterations = 50
            self.model.opt.ls_iterations = 10
            
        except Exception as e:
            self.get_logger().error(f'✗ Failed to load model: {e}')
            raise
        
        # ジョイント名の取得
        self.joint_names = []
        for i in range(self.model.njnt):
            joint_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if joint_name and joint_name in ['1', '2', '3', '4', '5', '6']:
                self.joint_names.append(joint_name)
        self.joint_names.sort()  # ソート
        
        self.get_logger().info(f'Detected joints: {self.joint_names}')
        self.get_logger().info(f'MuJoCo actuator count: {self.model.nu}')
        
        # 制御モードの決定
        if self.model.nu == 0:
            self.control_mode = 'position'  # 直接位置制御
            self.get_logger().warn('No actuators detected. Using position control mode.')
        else:
            self.control_mode = 'torque'  # トルク制御
            self.get_logger().info('Using torque control mode.')
        
        # ジョイントインデックスのマッピング
        self.joint_indices = {}
        for name in self.joint_names:
            for i in range(self.model.njnt):
                jnt_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, i)
                if jnt_name == name:
                    self.joint_indices[name] = i
                    break
        
        # 目標位置の初期化
        self.target_positions = np.zeros(len(self.joint_names))
        self.trajectory_lock = threading.Lock()
        self.current_trajectory = None
        self.trajectory_start_time = None
        
        # ROS2パブリッシャー
        self.joint_state_pub = self.create_publisher(
            JointState, 
            '/joint_states', 
            10
        )
        
        # カメラパブリッシャー
        self.top_camera_pub = self.create_publisher(Image, '/top_camera', 10)
        self.side_camera_pub = self.create_publisher(Image, '/side_camera', 10)
        self.wrist_camera_pub = self.create_publisher(Image, '/wrist_camera', 10)
        
        self.top_camera_info_pub = self.create_publisher(CameraInfo, '/top_camera/camera_info', 10)
        self.side_camera_info_pub = self.create_publisher(CameraInfo, '/side_camera/camera_info', 10)
        self.wrist_camera_info_pub = self.create_publisher(CameraInfo, '/wrist_camera/camera_info', 10)
        
        # ROS2サブスクライバー
        self.arm_trajectory_sub = self.create_subscription(
            JointTrajectory,
            '/arm_controller/joint_trajectory',
            self.arm_trajectory_callback,
            10
        )
        
        self.gripper_trajectory_sub = self.create_subscription(
            JointTrajectory,
            '/gripper_controller/joint_trajectory',
            self.gripper_trajectory_callback,
            10
        )
        
        # レンダラーの設定
        self.viewer = None
        if self.render:
            self.viewer_thread = threading.Thread(target=self._run_viewer, daemon=True)
            self.viewer_thread.start()
        
        # カメラレンダラーの設定
        self.renderer = mujoco.Renderer(self.model, self.camera_height, self.camera_width)
        
        # カメラオブジェクトの作成
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE  # フリーカメラモード
        
        # カメラ設定の取得
        self.camera_configs = self._get_camera_ids()
        
        # シミュレーションタイマー
        timer_period = 1.0 / self.update_rate
        self.sim_timer = self.create_timer(timer_period, self.simulation_step)
        
        # カメラパブリッシュタイマー（30Hz）
        self.camera_timer = self.create_timer(1.0 / 30.0, self.publish_camera_images)
        
        self.get_logger().info('MuJoCo simulation node started')
    
    def _get_camera_ids(self):
        """Get camera IDs (using fixed camera positions)"""
        # URDFからはカメラが作成されないため、固定カメラ位置を定義
        # カメラIDの代わりに、カメラ設定を辞書として保存
        camera_configs = {
            'top_camera': {
                'type': 'fixed',
                'pos': np.array([0.0, -0.3, -0.8]),    # [x前後, y左右, z上下] - 真上に配置
                'lookat': np.array([0.0, -0.3, 0.0]), # カメラが向く位置 - 真下（地面）を見る
            },
            'side_camera': {
                'type': 'fixed',
                'pos': np.array([0.8, -0.3, -0.1]),    # [x前後, y左右, z上下]
                'lookat': np.array([0.0, -0.3, 0.0]), # カメラが向く位置
            },
            'wrist_camera': {
                'type': 'body_attached',
                'body_name': 'gripper',
                'offset': np.array([0.0, -0.1, -0.1]), # [x前, y左, z上] - 横から見る（y=0.1で横10cm）
            }
        }
        
        # ボディIDを取得（wrist_cameraのため）
        for cam_name, config in camera_configs.items():
            if config['type'] == 'body_attached':
                body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, config['body_name'])
                if body_id >= 0:
                    config['body_id'] = body_id
                    self.get_logger().info(f'Camera setting: {cam_name} -> {config["body_name"]} follows')
                else:
                    self.get_logger().warn(f'Body not found: {config["body_name"]}')
            else:
                self.get_logger().info(f'Camera setting: {cam_name} -> fixed position {config["pos"]}')
        
        return camera_configs
    
    def _run_viewer(self):
        """Run viewer in a separate thread"""
        try:
            with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
                self.viewer = viewer
                while viewer.is_running() and not self.shutdown_flag.is_set():
                    time.sleep(0.01)
                # 停止フラグが設定されたらビューワーを閉じる
                if self.shutdown_flag.is_set():
                    viewer.close()
        except Exception as e:
            self.get_logger().error(f'Viewer error: {e}')
        finally:
            self.viewer = None
    
    def arm_trajectory_callback(self, msg: JointTrajectory):
        """Arm trajectory callback"""
        with self.trajectory_lock:
            self.current_trajectory = msg
            self.trajectory_start_time = self.get_clock().now()
        
        self.get_logger().info(
            f'✓ Arm trajectory received: {len(msg.points)} points, joints: {msg.joint_names}'
        )
        if len(msg.points) > 0:
            self.get_logger().info(
                f'  Target position: {msg.points[0].positions}, time: {msg.points[0].time_from_start.sec}s'
            )
    
    def gripper_trajectory_callback(self, msg: JointTrajectory):
        """Gripper trajectory callback"""
        # グリッパー（ジョイント6）の制御
        if len(msg.points) > 0 and len(msg.points[0].positions) > 0:
            target_pos = msg.points[0].positions[0]
            
            # ジョイント6のインデックスを取得
            if '6' in self.joint_indices:
                idx = self.joint_indices['6']
                qpos_idx = self.model.jnt_qposadr[idx]
                self.data.qpos[qpos_idx] = target_pos
            
            self.get_logger().info(f'Gripper position set: {target_pos:.3f}')
    
    def simulation_step(self):
        """Simulation step"""
        # トラジェクトリの補間
        with self.trajectory_lock:
            if self.current_trajectory is not None:
                self._interpolate_trajectory()
        
        if self.control_mode == 'position':
            # 直接位置制御モード（アクチュエーターなし）
            # 位置を直接設定する方法を使用
            has_control = False
            for i, joint_name in enumerate(self.joint_names[:5]):  # "1"-"5"のみ
                if joint_name in self.joint_indices:
                    idx = self.joint_indices[joint_name]
                    qpos_idx = self.model.jnt_qposadr[idx]
                    
                    current_pos = self.data.qpos[qpos_idx]
                    target_pos = self.target_positions[i]
                    error = target_pos - current_pos
                    
                    # 滑らかに移動するために、小さなステップで位置を更新
                    # 最大ステップサイズを制限
                    max_step = 0.05  # rad per simulation step (0.01から0.05に変更 = 5倍速)
                    step = np.clip(error, -max_step, max_step)
                    
                    # 位置を更新
                    self.data.qpos[qpos_idx] = current_pos + step
                    
                    # デバッグ：大きなエラーがある場合のみログ出力
                    if abs(error) > 0.01 and not has_control:
                        self.get_logger().info(
                            f'Position control - J{joint_name}: target={target_pos:.3f}, '
                            f'current={current_pos:.3f}, error={error:.3f}, '
                            f'step={step:.3f}'
                        )
                        has_control = True
            
            # 位置を変更した後、物理状態を更新
            mujoco.mj_forward(self.model, self.data)
        else:
            # トルク制御モード（アクチュエーターあり）
            has_control = False
            for i, joint_name in enumerate(self.joint_names[:5]):  # "1"-"5"のみ
                if joint_name in self.joint_indices:
                    idx = self.joint_indices[joint_name]
                    qpos_idx = self.model.jnt_qposadr[idx]
                    qvel_idx = self.model.jnt_dofadr[idx]
                    
                    # PD制御（強力なゲイン）
                    kp = 1000.0  # 位置ゲイン
                    kd = 100.0   # 速度ゲイン
                    
                    error = self.target_positions[i] - self.data.qpos[qpos_idx]
                    vel_error = -self.data.qvel[qvel_idx]
                    
                    ctrl_idx = i  # コントロールインデックス
                    if ctrl_idx < self.model.nu:
                        # 制御信号を計算
                        control_signal = kp * error + kd * vel_error
                        # トルク制限を適用（effort limitから）
                        max_torque = 10.0  # URDFのeffort limit
                        control_signal = np.clip(control_signal, -max_torque, max_torque)
                        self.data.ctrl[ctrl_idx] = control_signal
                        
                        # デバッグ：大きなエラーがある場合のみログ出力
                        if abs(error) > 0.01 and not has_control:
                            self.get_logger().info(
                                f'Torque control - J{joint_name}: target={self.target_positions[i]:.3f}, '
                                f'current={self.data.qpos[qpos_idx]:.3f}, error={error:.3f}, '
                                f'torque={control_signal:.3f}'
                            )
                            has_control = True
        
        # シミュレーションステップ
        mujoco.mj_step(self.model, self.data)
        
        # ビューワーの同期
        if self.viewer is not None:
            self.viewer.sync()
        
        # JointStateのパブリッシュ
        self.publish_joint_states()
    
    def _interpolate_trajectory(self):
        """Interpolate trajectory"""
        if self.current_trajectory is None or self.trajectory_start_time is None:
            return
        
        current_time = self.get_clock().now()
        elapsed = (current_time - self.trajectory_start_time).nanoseconds / 1e9
        
        # 現在時刻に対応するポイントを見つける
        for i, point in enumerate(self.current_trajectory.points):
            point_time = point.time_from_start.sec + point.time_from_start.nanosec / 1e9
            
            if elapsed <= point_time:
                # 線形補間
                if i == 0:
                    # 最初のポイント：現在位置から補間
                    # 開始位置から目標位置へ補間
                    alpha = elapsed / point_time if point_time > 0 else 1.0
                    
                    for j, joint_name in enumerate(self.current_trajectory.joint_names):
                        if joint_name in ['1', '2', '3', '4', '5']:
                            idx = ['1', '2', '3', '4', '5'].index(joint_name)
                            idx_in_model = self.joint_indices.get(joint_name)
                            if idx_in_model is not None:
                                qpos_idx = self.model.jnt_qposadr[idx_in_model]
                                current_pos = self.data.qpos[qpos_idx]
                                # 現在位置から目標位置へ補間
                                self.target_positions[idx] = (
                                    (1 - alpha) * current_pos +
                                    alpha * point.positions[j]
                                )
                else:
                    # 補間
                    prev_point = self.current_trajectory.points[i-1]
                    prev_time = prev_point.time_from_start.sec + prev_point.time_from_start.nanosec / 1e9
                    
                    alpha = (elapsed - prev_time) / (point_time - prev_time)
                    
                    for j, joint_name in enumerate(self.current_trajectory.joint_names):
                        if joint_name in ['1', '2', '3', '4', '5']:
                            idx = ['1', '2', '3', '4', '5'].index(joint_name)
                            self.target_positions[idx] = (
                                (1 - alpha) * prev_point.positions[j] +
                                alpha * point.positions[j]
                            )
                break
        else:
            # トラジェクトリ終了
            if len(self.current_trajectory.points) > 0:
                last_point = self.current_trajectory.points[-1]
                for j, joint_name in enumerate(self.current_trajectory.joint_names):
                    if joint_name in ['1', '2', '3', '4', '5']:
                        idx = ['1', '2', '3', '4', '5'].index(joint_name)
                        self.target_positions[idx] = last_point.positions[j]
                
                self.get_logger().info('✓ Trajectory completed')
            
            self.current_trajectory = None
            self.trajectory_start_time = None
    
    def publish_joint_states(self):
        """Publish joint states"""
        msg = JointState()
        msg.header = Header()
        msg.header.stamp = self.get_clock().now().to_msg()
        
        for joint_name in self.joint_names:
            if joint_name in self.joint_indices:
                idx = self.joint_indices[joint_name]
                qpos_idx = self.model.jnt_qposadr[idx]
                qvel_idx = self.model.jnt_dofadr[idx]
                
                msg.name.append(joint_name)
                msg.position.append(float(self.data.qpos[qpos_idx]))
                msg.velocity.append(float(self.data.qvel[qvel_idx]))
                msg.effort.append(0.0)
        
        self.joint_state_pub.publish(msg)
    
    def publish_camera_images(self):
        """Publish camera images"""
        timestamp = self.get_clock().now().to_msg()
        
        for cam_name, config in self.camera_configs.items():
            try:
                # カメラポーズを設定
                if config['type'] == 'fixed':
                    # 固定カメラ
                    camera_pos = config['pos']
                    lookat_pos = config['lookat']
                    
                elif config['type'] == 'body_attached':
                    # ボディに追従するカメラ
                    if 'body_id' in config:
                        body_id = config['body_id']
                        # ボディの位置を取得
                        body_pos = self.data.xpos[body_id].copy()
                        body_mat = self.data.xmat[body_id].reshape(3, 3).copy()
                        
                        # オフセットを適用
                        offset = config['offset']
                        camera_pos = body_pos + body_mat @ offset
                        
                        # カメラがgripperの先端方向を向くように
                        # gripperの前方（手先方向）を注視点に設定
                        forward_offset = np.array([0.0, -0.01, -0.075])
                        lookat_pos = body_pos + body_mat @ forward_offset
                    else:
                        # body_idがない場合はデフォルト
                        camera_pos = np.array([0.0, 0.0, 0.5])
                        lookat_pos = np.array([0.0, 0.0, 0.0])
                else:
                    camera_pos = np.array([0.0, 0.0, 0.5])
                    lookat_pos = np.array([0.0, 0.0, 0.0])
                
                # MjvCameraを設定（球面座標系）
                direction = camera_pos - lookat_pos
                distance = float(np.linalg.norm(direction))
                
                if distance > 0:
                    direction = direction / distance
                    # lookat位置
                    self.camera.lookat[:] = lookat_pos
                    # 距離
                    self.camera.distance = distance
                    # azimuth (水平角、度)
                    azimuth = np.arctan2(direction[1], direction[0]) * 180.0 / np.pi
                    self.camera.azimuth = float(azimuth)
                    # elevation (仰角、度)
                    elevation = np.arcsin(np.clip(direction[2], -1, 1)) * 180.0 / np.pi
                    self.camera.elevation = float(elevation)
                
                # シーンを更新してレンダリング
                self.renderer.update_scene(self.data, self.camera)
                pixels = self.renderer.render()
                
                # ROS Image メッセージを作成
                img_msg = Image()
                img_msg.header.stamp = timestamp
                img_msg.header.frame_id = cam_name
                img_msg.height = self.camera_height
                img_msg.width = self.camera_width
                img_msg.encoding = 'rgb8'
                img_msg.is_bigendian = 0
                img_msg.step = self.camera_width * 3
                img_msg.data = pixels.tobytes()
                
                # パブリッシュ
                if cam_name == 'top_camera':
                    self.top_camera_pub.publish(img_msg)
                    self.top_camera_info_pub.publish(
                        self._create_camera_info(timestamp, cam_name)
                    )
                elif cam_name == 'side_camera':
                    self.side_camera_pub.publish(img_msg)
                    self.side_camera_info_pub.publish(
                        self._create_camera_info(timestamp, cam_name)
                    )
                elif cam_name == 'wrist_camera':
                    self.wrist_camera_pub.publish(img_msg)
                    self.wrist_camera_info_pub.publish(
                        self._create_camera_info(timestamp, cam_name)
                    )
                    
            except Exception as e:
                self.get_logger().error(f'Camera rendering error ({cam_name}): {e}')
                import traceback
                traceback.print_exc()
    
    def _create_camera_info(self, timestamp, frame_id):
        """Create CameraInfo message"""
        cam_info = CameraInfo()
        cam_info.header.stamp = timestamp
        cam_info.header.frame_id = frame_id
        cam_info.height = self.camera_height
        cam_info.width = self.camera_width
        
        # 簡易的なカメラ行列（適宜調整）
        fx = fy = 500.0
        cx = self.camera_width / 2.0
        cy = self.camera_height / 2.0
        
        cam_info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        cam_info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        cam_info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        cam_info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        
        return cam_info
    
    def destroy_node(self):
        """Destroy node"""
        self.get_logger().info('Shutting down node...')
        # 停止フラグを設定
        self.shutdown_flag.set()
        # ビューワースレッドの終了を待つ
        if hasattr(self, 'viewer_thread') and self.viewer_thread.is_alive():
            self.viewer_thread.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    
    node = None
    try:
        node = MuJoCoSimNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('\nCtrl+C detected, shutting down...')
    except Exception as e:
        print(f'Error: {e}')
        import traceback
        traceback.print_exc()
    finally:
        # ノードを適切に破棄
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
