"""Download a zip archive from the web and extract it.

Writes the zip file and the files it contains to a folder of raw data.
"""

from pathlib import Path

import click
import requests


@click.command()
@click.option(
    "--url", type=str, required=True, help="URL of the zip archive to download."
)
@click.option(
    "--write-to",
    type=click.Path(file_okay=False),
    required=True,
    help="Folder to save the raw data in (created if it doesn't exist).",
)
def main(url, write_to):
    """Download the CSV at URL."""
    write_to = Path(write_to)

    # create the folder if it doesn't exist (git does not track empty folders)
    write_to.mkdir(parents=True, exist_ok=True)

    data_path = write_to / Path(url).name

    # download the data if we don't already have a copy
    if data_path.exists():
        click.echo(f"Already downloaded: {data_path}")
        return

    response = requests.get(url, timeout=60)
    response.raise_for_status()
    data_path.write_bytes(response.content)

    click.echo(f"Saved {data_path}")


if __name__ == "__main__":
    main()