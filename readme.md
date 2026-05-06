In the first 500k step

model = PPO(
    "CnnPolicy",
    env,
    verbose=1,
    tensorboard_log="./tensorboard_logs/",
    learning_rate=3e-4,  
    n_steps=1024,     
    batch_size=512,    
    n_epochs=10,      
    ent_coef=0.1,        
    vf_coef=1.0,         
    clip_range=0.2,
    gae_lambda=0.95
)

In the second 500k step, model reach it limit,to let the model focus on finetuning
so I set 
learning_rate=1e-4
ent_coef=0.02


the average performance in the final model mspacman_1M = 1800
<br>
<img src="mspacman_replay.gif" alt="Demo of the app's login flow" width="200" height="250">