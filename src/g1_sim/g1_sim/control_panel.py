"""Desktop hold-to-move panel for the simulated G1; not a safety controller."""
import json
import math
import time
import tkinter as tk
from tkinter import ttk

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from geometry_msgs.msg import Twist
from std_msgs.msg import String

from .control_state import HoldControl

# Conservative starting commands; higher settings remain user-selectable and unvalidated.
DEFAULT_SPEED = 0.15
DEFAULT_YAW = 0.15


class PanelNode(Node):
    def __init__(self):
        super().__init__('g1_control_panel')
        self.pub = self.create_publisher(Twist, '/g1/cmd_vel', 10)
        self.slam_status = None
        self.status_received_at = None
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(String, '/g1/slam/status', self.on_status, qos)

    def on_status(self, msg):
        try:
            result = json.loads(msg.data)
            if isinstance(result, dict):
                self.slam_status = result
                self.status_received_at = time.monotonic()
        except (ValueError, TypeError):
            pass

    def publish_command(self, command):
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = command
        self.pub.publish(msg)


class ControlPanel:
    def __init__(self, root, node):
        self.root, self.node = root, node
        self.state = HoldControl()
        self.last_sent = 0.0
        self.closed = False
        root.title('G1 Simulation Control')
        root.configure(bg='#111827')
        root.minsize(440, 520)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.bind('<ButtonRelease-1>', self.release, add='+')
        root.bind('<FocusOut>', self.focus_out, add='+')

        style = ttk.Style(root)
        style.theme_use('clam')
        style.configure('Panel.TFrame', background='#111827')
        style.configure('Title.TLabel', background='#111827', foreground='#f8fafc', font=('TkDefaultFont', 18, 'bold'))
        style.configure('Body.TLabel', background='#111827', foreground='#cbd5e1', font=('TkDefaultFont', 10))
        style.configure('Status.TLabel', background='#111827', foreground='#93c5fd', font=('TkDefaultFont', 10, 'bold'))
        style.configure('Move.TButton', font=('TkDefaultFont', 11, 'bold'), padding=12)
        style.configure('Stop.TButton', font=('TkDefaultFont', 12, 'bold'), padding=10,
                        background='#b91c1c', foreground='white')
        style.map('Stop.TButton', background=[('active', '#dc2626')])
        frame = ttk.Frame(root, style='Panel.TFrame', padding=20)
        frame.pack(fill='both', expand=True)
        ttk.Label(frame, text='G1  /  CONTROL', style='Title.TLabel').pack(anchor='w')
        ttk.Label(frame, text='SIMULATION ONLY  ·  Hold a button to move', style='Body.TLabel').pack(anchor='w', pady=(4, 14))
        self.connection = ttk.Label(frame, text='Waiting for command subscriber…', style='Status.TLabel')
        self.connection.pack(anchor='w')
        self.output = ttk.Label(frame, text='Command: idle', style='Body.TLabel')
        self.output.pack(anchor='w', pady=(4, 12))

        controls = ttk.Frame(frame, style='Panel.TFrame')
        controls.pack(fill='x')
        for i in range(3):
            controls.columnconfigure(i, weight=1, uniform='move')
        for label, direction, row, column in [('FORWARD', 'forward', 0, 1), ('↶ LEFT', 'left', 1, 0),
                                               ('↷ RIGHT', 'right', 1, 2), ('BACK', 'backward', 2, 1)]:
            button = ttk.Button(controls, text=label, style='Move.TButton', takefocus=False)
            button.grid(row=row, column=column, sticky='ew', padx=3, pady=3)
            if direction == 'backward':
                button.state(['disabled'])
            button.bind('<ButtonPress-1>', lambda event, d=direction: self.press(d))
            button.bind('<Leave>', self.leave)
        ttk.Button(controls, text='STOP', style='Stop.TButton', command=self.stop, takefocus=False).grid(
            row=1, column=1, sticky='ew', padx=3, pady=3)
        ttk.Label(frame, text='Left / right turn while moving forward. Back is disabled.', style='Body.TLabel').pack(anchor='w', pady=(12, 4))

        self.speed = tk.DoubleVar(value=DEFAULT_SPEED)
        self.yaw = tk.DoubleVar(value=DEFAULT_YAW)
        self.speed_text = ttk.Label(frame, style='Body.TLabel')
        self.speed_text.pack(anchor='w', pady=(4, 0))
        ttk.Scale(frame, from_=0., to=1.0, variable=self.speed).pack(fill='x')
        self.yaw_text = ttk.Label(frame, style='Body.TLabel')
        self.yaw_text.pack(anchor='w', pady=(4, 0))
        ttk.Scale(frame, from_=0., to=1.0, variable=self.yaw).pack(fill='x')

        ttk.Separator(frame).pack(fill='x', pady=14)
        ttk.Label(frame, text='MAPPING STATUS', style='Status.TLabel').pack(anchor='w')
        self.slam = ttk.Label(frame, text='No SLAM status received', style='Body.TLabel', justify='left')
        self.slam.pack(anchor='w', pady=(4, 6))
        ttk.Label(frame, text='Status counts do not measure map accuracy.\nStop is a zero-velocity request, not an emergency stop.',
                  style='Body.TLabel', justify='left').pack(anchor='w')
        self.loop()

    def connected(self):
        return self.node.pub.get_subscription_count() > 0

    def press(self, direction):
        if direction == 'backward':
            return
        if self.state.press(direction, self.connected()):
            self.send_current()

    def send_current(self):
        command = self.state.command(self.speed.get(), self.yaw.get(), self.connected())
        if command is not None:
            self.node.publish_command(command)
            self.last_sent = time.monotonic()

    def stop(self):
        self.state.stop()
        self.node.publish_command((0., 0., 0.))

    def release(self, event=None):
        if self.state.active is not None:
            self.stop()

    def leave(self, event=None):
        # Sliding outside a held button cancels motion; do not resume on re-entry.
        self.release()

    def focus_out(self, event=None):
        self.root.after_idle(self.check_focus)

    def check_focus(self):
        if not self.closed and self.root.focus_get() is None:
            self.release()

    def loop(self):
        if self.closed:
            return
        rclpy.spin_once(self.node, timeout_sec=0)
        now = time.monotonic()
        connected = self.connected()
        if self.state.active is not None and not connected:
            self.stop()
        if self.state.active is not None and now - self.last_sent >= .1:
            self.send_current()
        self.connection.config(text='Command subscriber detected' if connected else 'Waiting for command subscriber…')
        command = self.state.command(self.speed.get(), self.yaw.get(), connected)
        self.output.config(text=(f'Command: vx {command[0]:+.2f} m/s  ·  yaw {command[2]:+.2f} rad/s'
                                 if command else 'Command: idle'))
        self.speed_text.config(text=f'Requested forward speed  {self.speed.get():.2f} m/s')
        self.yaw_text.config(text=f'Requested turn rate  {self.yaw.get():.2f} rad/s (experimental > 0.2)')
        status, received = self.node.slam_status, self.node.status_received_at
        if status is None or received is None:
            text = 'No SLAM status received (optional)'
        elif now - received > 12:
            text = f'SLAM status stale ({now - received:.0f}s since receipt)'
        else:
            age = status.get('info_wall_age_s')
            info = (f'{age + now - received:.1f}s ago'
                    if isinstance(age, (int, float)) and math.isfinite(age) and age >= 0
                    else 'not received')
            text = (f"Graph nodes: {status.get('graph_nodes', '—')}  ·  Info samples: {status.get('info_samples', '—')}\n"
                    f'Last RTAB-Map info: {info}')
        if status is not None and received is not None:
            age = status.get('icp_info_wall_age_s')
            if status.get('odometry_mode') == 'kiss':
                odom_age = status.get('odometry_wall_age_s')
                diagnostic = status.get('kiss_diagnostics')
                warning = diagnostic.get('warning_latched') if isinstance(diagnostic, dict) else None
                if warning:
                    text += f'\nKISS warning: {warning} — stop moving'
                if now - received > 12 or not isinstance(odom_age, (int, float)) or not math.isfinite(odom_age) or odom_age < 0 or odom_age + now - received > 5:
                    text += '\nKISS odometry: missing or stale — stop moving'
                else:
                    text += '\nKISS odometry received; tracking/accuracy unknown'
            if status.get('odometry_mode') == 'icp':
                if now - received > 12 or not isinstance(age, (int, float)) or not math.isfinite(age) or age < 0 or age + now - received > 5:
                    text += '\nICP status: unknown or stale'
                elif status.get('icp_lost') is True:
                    text += '\nICP LOST — map pose unavailable; stop moving'
                elif status.get('icp_lost') is False:
                    text += '\nICP reports tracking (accuracy unverified)'
                else:
                    text += '\nICP status: waiting'
        self.slam.config(text=text)
        self.root.after(50, self.loop)

    def close(self):
        if self.closed:
            return
        self.stop()
        self.closed = True
        self.root.destroy()


def main(args=None):
    rclpy.init(args=args)
    node = root = None
    try:
        node = PanelNode()
        root = tk.Tk()
        ControlPanel(root, node)
        root.mainloop()
    except KeyboardInterrupt:
        # ROS may already have invalidated its context when SIGINT arrives.
        if node is not None and rclpy.ok():
            try:
                node.publish_command((0., 0., 0.))
            except Exception:
                # A shutdown can race with the publish; do not hide unrelated failures.
                if rclpy.ok():
                    raise
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
