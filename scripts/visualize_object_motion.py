import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go


def visualize(directory):
    directory = Path(directory)
    meta = json.loads((directory / 'metadata.json').read_text())
    scans = np.load(directory / 'lidar_scans.npz')
    truth = pd.read_csv(directory / 'object_ground_truth.csv')
    commands = pd.read_csv(directory / 'object_commands.csv')
    robot = pd.read_csv(directory / 'robot_pose.csv').sort_values('timestamp').drop_duplicates('timestamp')
    if robot.empty or truth.empty or not meta['completed']:
        raise ValueError('Complete experiment with robot and object ground truth required')
    ranges, times, phases = scans['ranges'], scans['timestamps'], scans['phases']
    start = meta['motion_start']
    angles = float(scans['angle_min']) + np.arange(ranges.shape[1])*float(scans['angle_increment']) + meta['lidar_yaw']
    translation = np.asarray(meta['lidar_translation'][:2])
    qx,qy,qz,qw = (robot[k].to_numpy() for k in ('qx','qy','qz','qw'))
    yaw = np.unwrap(np.arctan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz)))
    rx, ry, heading = (np.interp(times, robot.timestamp, v) for v in (robot.x, robot.y, yaw))
    valid = np.isfinite(ranges) & (ranges >= scans['range_min']) & (ranges <= scans['range_max'])
    stationary = np.max(np.hypot(rx-rx[0],ry-ry[0])) < .02 and np.max(abs(heading-heading[0])) < .02
    background = np.median(np.where(valid[phases=='background'], ranges[phases=='background'], np.inf), axis=0) if stationary and np.any(phases=='background') else None
    def points(i):
        r = ranges[i, valid[i]]
        a = angles[valid[i]]
        x, y = r*np.cos(a)+translation[0], r*np.sin(a)+translation[1]
        c,s = np.cos(heading[i]),np.sin(heading[i])
        return rx[i]+c*x-s*y, ry[i]+s*x+c*y
    groups = {o['id']: truth[truth.object_id==o['id']].sort_values('timestamp').drop_duplicates('timestamp') for o in meta['scenario']['objects']}
    fig, ax = plt.subplots(figsize=(10,8))
    for i in np.flatnonzero(phases=='background')[::10]:
        x,y = points(i); ax.scatter(x,y,s=1,c='gray',alpha=.15)
    for name,g in groups.items():
        ax.plot(g.x,g.y,label=name); ax.scatter(g.x.iloc[0],g.y.iloc[0],s=30)
    ax.plot(rx,ry,label='robot ground truth'); ax.set_aspect('equal'); ax.legend(); ax.set_xlabel('World x (m)'); ax.set_ylabel('World y (m)'); ax.set_title('Actual object trajectories (evaluation frame)')
    fig.tight_layout(); fig.savefig(directory/'lidar_trajectory.png',dpi=150); plt.close(fig)
    fig, axes = plt.subplots(2,1,figsize=(12,8),sharex=True)
    for name,g in groups.items():
        c=commands[commands.object_id==name]
        for axis,field in zip(axes,'xy'):
            line,=axis.plot(c.timestamp-start,c[field],label=f'{name} command')
            axis.plot(g.timestamp-start,g[field],'--',color=line.get_color(),label=f'{name} actual')
            axis.set_ylabel(f'World {field} (m)'); axis.legend(); axis.grid(alpha=.3)
    axes[-1].set_xlabel('Elapsed simulation time (s)'); fig.tight_layout(); fig.savefig(directory/'motion_summary.png',dpi=150); plt.close(fig)
    def traces(i):
        x,y=points(i)
        data=[go.Scattergl(x=x,y=y,mode='markers',marker=dict(size=3,color='gray'),name='LiDAR')]
        if background is not None:
            foreground=(background[valid[i]]-ranges[i,valid[i]])>.1
            data.append(go.Scattergl(x=x[foreground],y=y[foreground],mode='markers',marker=dict(size=5,color='blue'),name='Foreground'))
        data.append(go.Scatter(x=[rx[i]],y=[ry[i]],mode='markers',marker=dict(size=10,color='black'),name='Robot ground truth'))
        for obj in meta['scenario']['objects']:
            name=obj['id']; g=groups[name]; t=times[i]
            if g.empty or t<g.timestamp.iloc[0] or t>g.timestamp.iloc[-1]+.5:
                data.append(go.Scatter(x=[],y=[],name=name)); continue
            cx,cy=(np.interp(t,g.timestamp,g[k]) for k in 'xy'); w,h=np.asarray(obj['size'][:2])/2
            data.append(go.Scatter(x=[cx-w,cx+w,cx+w,cx-w,cx-w],y=[cy-h,cy-h,cy+h,cy+h,cy-h],mode='lines',name=name))
        return data
    # cap replay size without changing the recorded data
    indices=np.unique(np.linspace(0,len(times)-1,min(len(times),600),dtype=int))
    frames=[go.Frame(data=traces(i),name=str(i)) for i in indices]
    replay=go.Figure(data=traces(indices[0]),frames=frames)
    all_x=np.concatenate([points(i)[0] for i in indices]); all_y=np.concatenate([points(i)[1] for i in indices])
    replay.update_layout(title='LiDAR and object ground truth (world frame; evaluation only)',xaxis=dict(range=[float(all_x.min())-.5,float(all_x.max())+.5],title='World x (m)'),yaxis=dict(range=[float(all_y.min())-.5,float(all_y.max())+.5],scaleanchor='x',title='World y (m)'),updatemenus=[dict(type='buttons',buttons=[dict(label='Play',method='animate',args=[None,dict(frame=dict(duration=50,redraw=True),fromcurrent=True)]),dict(label='Pause',method='animate',args=[[None],dict(mode='immediate',frame=dict(duration=0))])])],sliders=[dict(steps=[dict(label=f'{times[i]-start:.2f}',method='animate',args=[[str(i)],dict(mode='immediate',frame=dict(duration=0,redraw=True))]) for i in indices])])
    replay.write_html(directory/'lidar_replay.html',include_plotlyjs=True)
    print(f'Visualizations saved to {directory}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('directory'); visualize(parser.parse_args().directory)
