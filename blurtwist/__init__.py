"""BlurTwist: the 6-DoF camera velocity (twist) from one motion-blurred photograph, with the camera on a robot arm.

Modules
  config      paths (data/, outputs/) and the session names of the real-robot data
  twist       the estimator: image Jacobian, cepstral blur vectors, sign-free robust fit
  scene, sim  the simulated FR3 + camera scene (MuJoCo) and blurred-frame rendering
  real        real photos: loading, camera model, ground-truth twist from the joint log
  kinematics  Franka FR3 forward kinematics and Jacobian (URDF)
  imaging     metrics, warping, reference matching, HDR+-style tile alignment
  deblur      non-blind deblurring with the robot's executed blur (Richardson-Lucy + TV)
  style       one plot style for every figure
"""
