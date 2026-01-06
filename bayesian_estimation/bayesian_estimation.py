import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float32MultiArray
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np
import time

class BayesFilter(Node):
    def __init__(self):
        super().__init__('bayes_filter_node')
        
        self.belief = np.zeros((20, 20))  # initial belief
        self.belief[10][10] = 1  # We know our initial position with 100% certainity

        self.action_probs = None
        self.obs_probs = None

        self.declare_parameter("show_plot", True)
        self.showPlot = self.get_parameter("show_plot").get_parameter_value().bool_value
        self.declare_parameter("plot_rate", 1.0)
        self.plotRate = self.get_parameter("plot_rate").get_parameter_value().double_value

        self.updateSub = self.create_subscription(
            String,
            "robot",
            self.estimationCb,
            1
        )

        self.beliefPub = self.create_publisher(
            Float32MultiArray,
            "belief",
            1
        )

        self.plt_update_timer = self.create_timer(1.0/self.plotRate, self.update_plot)

        if self.showPlot:
            plt.ion()
            plt.rcParams["grid.color"] = (0.5, 0.5, 0.5, 0.1)
            self.fig = plt.figure()
            self.update_plot()

    def estimationCb(self, msg: String):
        cmd_list = str.split(msg.data, " ")

        if self.action_probs is None or self.obs_probs is None:
            self.get_logger().info("Please setup models first.")
            return

        for cmd in cmd_list:
            if (
                cmd[0].capitalize() == "R"
                or cmd[0].capitalize() == "L"
                or cmd[0].capitalize() == "U"
                or cmd[0].capitalize() == "D"
            ):
                self.get_logger().info(f"Got Action: {cmd.capitalize()}")
                steps = int(cmd[1:])
                for _ in range(steps):
                    self.belief = self.action_update(cmd[0].capitalize())
                    self.update_plot()
                    time.sleep(1/self.plotRate)
            elif cmd[0].capitalize() == "X" or cmd[0].capitalize() == "Y":
                self.get_logger().info(f"Got Observation: {cmd.capitalize()}")
                self.belief = self.observation_update(cmd.capitalize())
                self.update_plot()
                time.sleep(1/self.plotRate)
            else:
                self.get_logger().info("Invalid input received.")
                continue

    def update_plot(self):
        if self.showPlot:
            try:
                for ax in self.fig.axes:
                    if ax.get_label() == "<colorbar>":
                        self.fig.delaxes(ax)
                self.fig.clear()
            except:
                pass
    
            plt.title("Robot Belief Model")
            plt.imshow(self.belief, origin="lower")
            plt.xticks(np.arange(0, 20, 5))
            plt.yticks(np.arange(0, 20, 5))
            plt.minorticks_on()
            minor_ticks = np.arange(0.5, 20.5, 1)
            plt.gca().xaxis.set_minor_locator(FixedLocator(minor_ticks))
            plt.gca().yaxis.set_minor_locator(FixedLocator(minor_ticks))
            plt.grid(True, which='minor', color='gray', linewidth=0.5, alpha=0.3)
            try:
                plt.colorbar()
            except:
                pass
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
        msg = Float32MultiArray()
        msg.data = self.belief.flatten().astype(float).tolist()
        self.beliefPub.publish(msg)

    """
        DO NOT CHANGE ANYTING ABOVE THIS LINE

        TO-DO: Implement the following functions to complete the Bayes Filter        
    """

    def setupModels(self):
        # Initialize the arrays for action and observation probabilities
        self.action_probs = [0.2,0.6,0.2]
        self.obs_probs = [0.1,0.2,0.4,0.2,0.1]


    def action_update(self, motion):
        '''
        Args:
        motion: string of direction of action. Can only be 'U', 'D', 'L', 'R'
        
        Function estimationCb() in this file calls this function when it receives an action command n times. Uses the current belief (self.belief) and the action to compute the new belief.
        
        Returns:
        new_belief: numpy array of new belief after action update
        '''
        new_belief = np.zeros(self.belief.shape)

        # Compute new belief and return based on current "motion" and current belief from self.belief
        # Task 1: ===============================================

        # Perform the action update here
        if motion == 'U':
            operation = (1,0)
        elif motion == 'D':
            operation = (-1,0)
        elif motion == 'L':
            operation = (0,-1)
        else:
            operation = (0,1)

        for idx_row in range(self.belief.shape[0]):
            for idx_col in range(self.belief.shape[1]):
                # For each cell (idx_row, idx_col), distribute its probability mass based on the motion model.
                # This represents: "If I am currently at this location and take the given action,
                # where will my probability mass go?" rather than "What is the total probability of being
                # at this location after the action?"
                # Each iteration contributes one portion of the total probability distribution for the next belief state.

                prior_prob_being_at_loc = self.belief[idx_row][idx_col]
                if prior_prob_being_at_loc == 0:
                    continue
                
                # 0step
                new_belief[idx_row][idx_col] += self.action_probs[0] * prior_prob_being_at_loc
                
                # 1step
                row_step1 = idx_row+operation[0]
                col_step1 =  idx_col+operation[1]
                if (row_step1 >= self.belief.shape[0] or row_step1 < 0) or (col_step1 >= self.belief.shape[1] or col_step1 < 0):
                    # Outside box
                    new_belief[idx_row][idx_col] += self.action_probs[1] * prior_prob_being_at_loc
                    new_belief[idx_row][idx_col] += self.action_probs[2] * prior_prob_being_at_loc
                    continue
                
                new_belief[row_step1][col_step1] += self.action_probs[1] * prior_prob_being_at_loc
                
                # 2step
                row_step2 = idx_row+2*operation[0]
                col_step2 =  idx_col+2*operation[1]
                if (row_step2 >= self.belief.shape[0] or row_step2 < 0) or (col_step2 >= self.belief.shape[1] or col_step2 < 0):
                    # Outside box
                    new_belief[row_step1][col_step1] += self.action_probs[2] * prior_prob_being_at_loc
                    continue
                new_belief[row_step2][col_step2] += self.action_probs[2] * prior_prob_being_at_loc
          
        # ========================================================
        
        # Normalize the belief
        new_belief = new_belief / np.sum(new_belief)
        self.belief = new_belief
        self.get_logger().info(f'Total Probability after Prediction step:{np.sum(new_belief)}')

        return new_belief

    def observation_update(self, obs):
        '''
        Args:
        obs: string of observation. Is of the form 'Xn' or 'Yn' where n is index of the observation. X10 means that the sensor thinks that all X values with index 10 are likely to be true. Y5 would mean that all Y values with index 5 are likely to be true.
        
        Function estimationCb() in this file calls this function when it receives an observation command. Uses the current belief (self.belief) and the observation to compute the new belief.
        
        Returns:
        new_belief: numpy array of new belief after sensor update
        '''
        new_belief = np.zeros(self.belief.shape)

        # Compute belief and return based on current "obs" and current belief from self.belief
        # Task 2: ===============================================
        axis, idx = obs[0], int(obs[1:])
        
        # Perform the sensor update here
        if axis == 'X':
            
            residual_prob_up = 0.0
            for prob_idx, idx_res in zip(range(2), range(-2,0)):
                if idx+idx_res<0:
                        residual_prob_up += self.obs_probs[prob_idx]
                else:
                    new_obs_prob = self.obs_probs[prob_idx]+residual_prob_up
                    new_belief[idx+idx_res, :] += new_obs_prob * self.belief[idx+idx_res, :]
                    residual_prob_up = 0
            
            residual_prob_down = 0.0
            for prob_idx, idx_res in zip(range(3,6), range(1,3)):
                if idx+idx_res>=self.belief.shape[0]:
                        residual_prob_down += self.obs_probs[prob_idx]
                else:
                    new_obs_prob = self.obs_probs[prob_idx]+residual_prob_down
                    new_belief[idx+idx_res, :] += new_obs_prob * self.belief[idx+idx_res, :]
                    residual_prob_down = 0
            
            new_obs_prob = self.obs_probs[2]+residual_prob_up+residual_prob_down
            new_belief[idx, :] += new_obs_prob * self.belief[idx, :]
            
        else:
            
            residual_prob_up = 0.0
            for prob_idx, idx_res in zip(range(2), range(-2,0)):
                if idx+idx_res<0:
                        residual_prob_up += self.obs_probs[prob_idx]
                else:
                    new_obs_prob = self.obs_probs[prob_idx]+residual_prob_up
                    new_belief[:, idx+idx_res] += new_obs_prob * self.belief[:, idx+idx_res]
                    residual_prob_up = 0
            
            residual_prob_down = 0.0
            for prob_idx, idx_res in zip(range(3,6), range(1,3)):
                if idx+idx_res>=self.belief.shape[0]:
                        residual_prob_down += self.obs_probs[prob_idx]
                else:
                    new_obs_prob = self.obs_probs[prob_idx]+residual_prob_down
                    new_belief[:, idx+idx_res] += new_obs_prob * self.belief[:, idx+idx_res]
                    residual_prob_down = 0
            
            new_obs_prob = self.obs_probs[2]+residual_prob_up+residual_prob_down
            new_belief[:, idx] += new_obs_prob * self.belief[:, idx]
        # ========================================================
        
        # Normalize the belief
        new_belief = new_belief / np.sum(new_belief)
        self.belief = new_belief
        self.get_logger().info(f'Total Probability after Correction step:{np.sum(new_belief)}')

        return new_belief

def main():
    rclpy.init()
    node = BayesFilter()
    node.setupModels()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()



if __name__ == '__main__':
    main()
